"""任务管理器自测：结束回调 / 子进程 stdin / 跨进程账本 / 质量状态。

> 2026-12-04：经典单窗口界面已**封存**（`legacy/gui_main_classic.py`），
> 原先第 1–8 节测的是旧 `Launcher` 的 `start_task`/`stop_task`/任务表控件，
> 随封存一并删除 —— 那些控件本体现在既不可达，也不应再被测试。
> 现用任务运行器是 `apps/_task_runner.py`，本文件守的是：
>
> 1. 统一结束回调（成功与失败都回调、退订后不再回调）；
> 2. 子进程 stdin 不继承控制台（否则子进程里 `input()` 会被永久吊住）；
> 3. 跨进程任务注册表（`apps/_task_registry.py`）与控制台「正在运行」列表；
> 4. 质量状态写进任务表 / 状态栏（退出码 0 也要能看到「仅供参考」）。
>
> 进程树「杀干净」的基础判据在 `apps/_task_runner.py --selftest` 与
> `selftest_window_mode.py` 的 `stop_by_owner` 段，本文件不重复造轮子。

用法::

    python tests/selftest_task_manager.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "apps").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def main() -> int:
    # 全程把跨进程账本指到临时目录：第 9 节起的 runner 任务会写 registry，
    # 不注入就会在真实 logs/tasks/ 下攒一堆"自测-*"记录。第 12 节还会再
    # 注入一次自己的临时路径，两处都是进程内有效，互不干扰。
    import tempfile

    import apps._task_registry as _reg_all

    _td_reg_all = tempfile.mkdtemp(prefix="task_registry_all_")
    _real_reg_all = _reg_all.REGISTRY_PATH
    _reg_all.REGISTRY_PATH = Path(_td_reg_all) / "_registry.jsonl"

    print("=" * 70)
    print("任务管理器自测（结束回调 / stdin / 跨进程账本 / 质量状态）")
    print("=" * 70)

    results: list[tuple[str, bool]] = []

    def ck(label: str, good: bool, detail: str = "") -> None:
        results.append((label, good))
        print(f"  [{'通过' if good else '不达标'}] {label}"
              + (f"（{detail}）" if detail else ""))

    py = sys.executable

    # ------------------------------------------------------------------ #
    # 9. 统一结束回调 / 子进程 stdin（测的是 apps/_task_runner.py）
    # ------------------------------------------------------------------ #
    #
    # "按钮点完就再无下文"正是它缺的东西：每个按钮各自传 ``on_done``，
    # 漏传一个（拍标定图 / 焦距估计 / 实时识别全都漏了）就永远停在
    # "已开始…"；**失败只写日志，状态条一个字都不说**。
    #
    # 反向自证：把 ``pump_once`` 里的 ``self._notify_finished(task)`` 删掉，
    # 下面第 1、3、4 条立刻红；把 ``_spawn`` 的 ``stdin=subprocess.DEVNULL``
    # 去掉，第 7 条立刻红。
    print("----- 9. 统一结束回调与 stdin（apps/_task_runner.py）-----")
    import subprocess
    import tempfile

    import apps._task_runner as tr

    # ignore_cleanup_errors=True：本节的短命子进程/读线程在 Windows 上可能
    # 还占着日志文件句柄，TemporaryDirectory 退出时删目录会偶发 WinError
    # 145「目录不是空的」，把整份测试染红（与判据无关）。残留目录只在系统
    # 临时目录，不进仓库；判据本身一个字没改。
    with tempfile.TemporaryDirectory(prefix="task_runner_",
                                     ignore_cleanup_errors=True) as td:
        runner = tr.TaskRunner(root=None, on_log=lambda _s: None,
                               log_dir=Path(td))
        finished: list = []
        runner.add_finish_listener(finished.append)

        def pump_until(tasks, seconds: float = 30.0, want: int = 0) -> None:
            """等任务结束**并且**结束回调都排空。

            2026-11-09：`t.running` 变 False 与 `_done_queue` 把完成事件入队
            之间有一个窗口。并行档（`-j auto`）下系统忙时，只等 `running`
            会在回调还没被 `pump_once()` 取到时就退出循环 —— 判据假红，
            而单独跑这个测试永远绿（11-09 连续两次 fast 档都栽在这两条）。
            `want` 让"要等几个回调"成为显式条件：**等的是判据真正要验的事**，
            产品若真没发回调，等满 seconds 后判据照旧变红，不会被掩盖。
            """
            end = time.monotonic() + seconds
            while (any(t.running for t in tasks) or len(finished) < want) \
                    and time.monotonic() < end:
                runner.pump_once()
                time.sleep(0.05)
            runner.pump_once()

        # 归属是起完之后**填在任务上**的（窗口的 ``_start`` 就是这么做的）：
        # ``start()`` 的签名必须保持 ``(cmd, title, on_done)`` —— 走查工具与
        # gui_budget 都用老签名的桩替换它，加关键字参数会让它们当场 TypeError。
        t_ok = runner.start([py, "-c", "print('half');print('done-ok')"],
                            "自测-成功")
        t_bad = runner.start(
            [py, "-c", "import sys;print('bad-line');sys.exit(3)"],
            "自测-失败")
        t_ok.owner = "mono"
        t_bad.owner = "mono"
        pump_until([t_ok, t_bad], want=2)
        got = {t.tid for t in finished}
        ck("成功与失败的任务**都**调了结束回调（各一次）",
           got == {t_ok.tid, t_bad.tid} and len(finished) == 2)
        ck("成功任务：ok=True、返回码 0", t_ok.ok and t_ok.exit_code == 0)
        ck("失败任务：ok=False，且回调照样被调（失败有出口）",
           (not t_bad.ok) and t_bad.exit_code == 3 and t_bad in finished)
        ck("回调带得回**日志尾**（失败原因不用翻日志才看得到）",
           any("bad-line" in line for line in t_bad.tail),
           )
        ck("回调带得回归属（owner），别的窗口才不会被误伤",
           t_ok.owner == "mono" and t_bad.owner == "mono")
        ck("失败任务的日志文件真的落盘了", t_bad.log_path is not None
           and t_bad.log_path.exists())

        # 退订之后不许再回调（窗口关了还往已销毁的控件上写就是 TclError）
        heard: list = []
        cb = heard.append
        runner.add_finish_listener(cb)
        runner.remove_finish_listener(cb)
        t_gone = runner.start([py, "-c", "print('bye')"], "自测-退订")
        pump_until([t_gone])
        ck("remove_finish_listener 之后不再回调", heard == [])

        # ---- stdin：**不许**继承控制台 ----
        # 为什么这条重要：子进程里任何一句 input()（``stereo/pair_source.py``
        # 在没有 tty 的路径上就有一处）会等一个永远不会有人敲的回车 ——
        # 任务永不结束、状态条永远"已开始…"、相机还被它占着。
        seen_kw: dict = {}
        real_popen = tr.subprocess.Popen

        class _SpyPopen(real_popen):                # type: ignore[misc,valid-type]
            def __init__(self, cmd, **kw):
                seen_kw.update(kw)
                super().__init__(cmd, **kw)

        tr.subprocess.Popen = _SpyPopen
        try:
            t_in = runner.start([py, "-c", "print('x')"], "自测-stdin")
        finally:
            tr.subprocess.Popen = real_popen
        pump_until([t_in])
        ck("起子进程时 stdin 被重定向（不继承控制台）",
           seen_kw.get("stdin") == subprocess.DEVNULL,
           f"实际 stdin={seen_kw.get('stdin')!r}")

        t_read = runner.start(
            [py, "-c", "import sys;d=sys.stdin.read();print('readlen',len(d),flush=True)"],
            "自测-读stdin")
        pump_until([t_read], seconds=15.0)
        ck("子进程读 stdin 立刻拿到 EOF（不会把界面吊死）",
           (not t_read.running) and t_read.exit_code == 0
           and any("readlen 0" in line for line in t_read.tail),
           f"返回码 {t_read.exit_code}，尾巴 {t_read.tail}")

    # ------------------------------------------------------------------ #
    # 10. 质量差也出结果，但质量状态必须记录并显示（2026-11-14 增）
    # ------------------------------------------------------------------ #
    #
    # 用户新原则：「凡是质量差，也要能出结果而不是自己中止程序，只有错误才是
    # 紧急的」+「质量状态等要记录显示」。底层 run_stereo_video.py 质量差时
    # 返回码 0、照常出产物，并打一行 [质量] verdict=... 标记。若 GUI 把
    # exit_code==0 一律显示成纯「完成」，用户就看不到质量状态 —— 这一节守的
    # 就是「完成」后面那句「仅供参考」不能丢，且不能反过来把「通过」推翻。
    #
    # 反向自证（字节级改坏→跑→还原）：
    #   把 run_all.quality_verdict 改成永远 return ""       -> ①③④⑥⑧⑩⑫ 红
    #   把 ok_with_warning 误当成 failed（failed 列表加它） -> ⑪ 红，exit=1
    print("----- 10. 质量差也出结果，但状态要看得见 -----")
    import io
    import json
    import shutil
    from collections import deque
    from contextlib import redirect_stderr, redirect_stdout
    from types import SimpleNamespace

    import apps._gui_console as gc
    from apps import run_all as ra

    td10 = tempfile.mkdtemp(prefix="quality_status_")
    try:
        mark = ('[质量] verdict=detection_quality dy_med=6.80 ratio=12.1 '
                '结果仅供参考（详见 traj3d.json["quality"]）')

        # 真跑 ConsoleWindow.refresh()：用替身当 self，验证「任务表那一行」
        # 真的被改了，而不是只测 helper 再手工拼一句「完成」。这样把 GUI
        # 接线去掉（永远显示「完成」）时，下面①②⑤⑥⑦会当场变红。
        class _Tree:
            def __init__(self):
                self.rows = []

            def get_children(self):
                return []

            def delete(self, *a):
                pass

            def insert(self, parent, index, iid=None, values=()):
                self.rows.append((iid, values))

            def exists(self, iid):
                return any(r[0] == iid for r in self.rows)

            def selection(self):
                return ()

            def selection_set(self, *a):
                pass

        class _Tasks:
            def __init__(self, items):
                self._items = items

            def tasks(self):
                return self._items

        class _App:
            def __init__(self, items):
                self.tasks = _Tasks(items)

        class _Proc:
            pid = 4321

        class _Task:
            def __init__(self, log_path, tail):
                self.tid = 1
                self.title = "离线双目"
                self.proc = _Proc()
                self.log_path = log_path
                self.tail = tail
                self.running = False
                self.exit_code = 0
                self.kill_note = ""

            def elapsed(self):
                return 1.0

        def _render(task):
            tree = _Tree()
            win = SimpleNamespace(tree=tree, app=_App([task]),
                                  _selected_tid=lambda: None)
            gc.ConsoleWindow.refresh(win)          # 未绑定方法：替身当 self
            return tree.rows[0][1][4]              # status 列

        # 判据 1：带标记的完整日志 -> 状态不再是纯「完成」、含「仅供参考」
        log_q = Path(td10) / "task_quality.log"
        log_q.write_text("处理：120 对\n" + mark + "\n[几何守卫] 已判读：done\n",
                         encoding="utf-8")
        state_q = _render(_Task(log_q, []))
        ck("① 带质量标记：任务表状态不再是纯「完成」", state_q != "完成")
        ck("② 带质量标记：状态含「质量差 / 仅供参考」语义",
           "仅供参考" in state_q and ("质量差" in state_q or "检出" in state_q),
           f"实际={state_q!r}")
        ck("③ verdict 被解析成 detection_quality",
           ra.quality_verdict(log_q.read_text(encoding="utf-8")) == "detection_quality")
        ck("④ GUI 控制台与 run_all 共用同一个质量后缀 helper（零重复）",
           hasattr(gc, "quality_note_of_task")
           and gc.quality_note_of_task is ra.quality_note_of_task)

        # 判据 2：不带标记 -> 仍是「完成」（正常路径一字不回归）
        log_plain = Path(td10) / "task_plain.log"
        log_plain.write_text("处理：120 对\n匹配：120/120（100.0%）\n", encoding="utf-8")
        ck("⑤ 不带标记：任务表状态仍是纯「完成」（正常路径不回归）",
           _render(_Task(log_plain, [])) == "完成")

        # 判据 4：ANSI / 编码噪声 / 多行 / 非法 UTF-8 -> 不抛异常、状态表照常渲染
        esc = chr(27)
        noisy_lines = [
            esc + "[31m" + mark + esc + "[0m",
            '[质量] verdict=geometry_mismatch dy_med=12.40 ratio=22.1 '
            '结果仅供参考（详见 traj3d.json["quality"]）',
            chr(0xFFFD) * 2 + " 乱码行",
        ]
        try:
            state_noisy = _render(_Task(None, noisy_lines))
            noisy_ok = (isinstance(state_noisy, str)
                        and state_noisy.startswith("完成")
                        and "仅供参考" in state_noisy)
        except Exception as exc:                       # noqa: BLE001
            state_noisy, noisy_ok = f"抛异常 {exc}", False
        ck("⑥ ANSI/编码噪声/多行：解析不抛异常、状态表照常渲染", noisy_ok,
           f"实际={state_noisy!r}")
        log_bad = Path(td10) / "task_badenc.log"
        log_bad.write_bytes(b"\xff\xfe\x00"
                            + "[质量] verdict=zero_match garbage\n".encode("utf-8"))
        try:
            bad_ok = isinstance(_render(_Task(log_bad, [])), str)
        except Exception:                              # noqa: BLE001
            bad_ok = False
        ck("⑦ 日志文件编码异常：不抛异常、状态仍是字符串", bad_ok)
        labels = {"detection_quality": "检出质量差",
                  "geometry_mismatch": "几何不一致",
                  "zero_match": "0 匹配",
                  "zero_hit": "0 检出"}
        ck("⑧ 四种 verdict 都显示成人话（检出/几何/0 匹配/0 检出）",
           all(kw in ra.quality_note(f"[质量] verdict={v} 结果仅供参考")
               for v, kw in labels.items()))

        # 判据 3：真跑 run_all.main() —— ok_with_warning 不推翻整体 ok
        sess = Path(td10) / "sess"
        sess.mkdir()
        (sess / "session.json").write_text(
            json.dumps({"left": {"video": "left.mp4"},
                        "right": {"video": "right.mp4"}}), encoding="utf-8")
        (sess / "left.mp4").write_bytes(b"")
        (sess / "right.mp4").write_bytes(b"")
        real_run = ra._run
        real_calib = ra._default_calib_files
        ra._default_calib_files = lambda root=ra.ROOT: []
        ra._run = lambda cmd, *, echo, metric_prefix: (
            0, deque(["处理：120 对", mark]), [])
        buf_out, buf_err = io.StringIO(), io.StringIO()
        rc = -1
        try:
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = ra.main(["--session", str(sess), "--steps", "tri", "--json"])
        finally:
            ra._run = real_run
            ra._default_calib_files = real_calib
        try:
            payload = json.loads(buf_out.getvalue().strip().splitlines()[-1])
        except Exception:                              # noqa: BLE001
            payload = {}
        tri = next((s for s in payload.get("steps", []) if s["name"] == "tri"), {})
        ck("⑩ run_all：tri 步记成 ok_with_warning + quality=verdict",
           tri.get("status") == "ok_with_warning"
           and tri.get("quality") == "detection_quality")
        ck("⑪ run_all：ok_with_warning 不推翻整体 ok（exit=0、ok=True、3=跳过未动）",
           rc == 0 and payload.get("ok") is True,
           f"rc={rc} ok={payload.get('ok')!r}")
        ck("⑫ run_all：结论/步骤日志里带「仅供参考」提示",
           "仅供参考" in buf_err.getvalue())
    finally:
        shutil.rmtree(td10, ignore_errors=True)

    # ------------------------------------------------------------------ #
    # 11. 单目标定 / 离线重建 / 录制：质量状态必须写进状态栏（2026-11-15 增）
    # ------------------------------------------------------------------ #
    #
    # 第 10 节守的是「任务表那一行」；这一节守的是**状态栏**（用户眼睛停留的地方）。
    # 三处的共同病根：底层质量差也返回 0、照常出产物，而界面只看退出码 ——
    # 于是「结果仅供参考」在屏幕上完全不出现。
    #
    # A（`visualization.json` 也带 quality）的判据在
    # `tests/selftest_stereo_branch.py` 的端到端用例里（那边有真跑 main() 的
    # harness，这里再抄一份 mocks 只会变成第二份真相）。本节守 B / C / D。
    #
    # 反向自证（字节级改坏→跑→还原）：
    #   `_mono_calib_quality_note` 永远 return ""        -> ①② 红
    #   `_on_offline_done` 把 zero_match 当 ok 显示      -> ④ 红
    print("----- 11. 标定 / 重建 / 录制：质量状态要写进状态栏 -----")

    import os

    import apps._gui_mono as mono_gui
    import apps._gui_stereo as stereo_gui

    class _Status:
        def __init__(self):
            self.text, self.level = "", ""

        def set_status(self, text, level="info"):
            self.text, self.level = text, level

    td11 = tempfile.mkdtemp(prefix="quality_gui_")
    real_mono_json = mono_gui.MONO_CALIB_JSON
    try:
        # ---------------- B：单目内参标定完成 ----------------
        cfg = Path(td11) / "config"
        cfg.mkdir()
        mono_json = cfg / "mono_calibration.json"
        bypass = cfg / "mono_calibration_unusable_20260101-101010_123.json"
        mono_gui.MONO_CALIB_JSON = mono_json

        class _MonoSelf:
            """`_on_calibrated` 的外部依赖只留状态条 + reload（其余都是空实现）。"""

            def __init__(self):
                self.status = _Status()
                self.app = SimpleNamespace(
                    state=SimpleNamespace(reload=lambda: None))

            def _alive(self):
                return True

            def _refresh_state(self):
                pass

            def _mono_calib_quality_note(self, path=None):
                return mono_gui.MonoWindow._mono_calib_quality_note(self, path)

        def _mono_done():
            me = _MonoSelf()
            mono_gui.MonoWindow._on_calibrated(
                me, SimpleNamespace(ok=True, exit_code=0,
                                    tail_text=lambda n: ""))
            return me.status

        # 质量差：calibrate_mono **不覆盖**正式路径，只写旁路诊断（usable=false）。
        # 正式文件判成"上一次成功"，只靠 mtime 才可能被排除 —— 这里故意给它
        # 更早的 mtime，证明取的是「最新那份产物」而不是「正式那一份」。
        mono_json.write_text(json.dumps(
            {"usable": True, "fx": 900.0, "quality": {"rms_px_max": 0.8}}),
            encoding="utf-8")
        bypass.write_text(json.dumps({
            "usable": False,
            "quality": {"grade": "不可用", "forced_unusable": True,
                        "verdict": "焦距抖动 12% 【仅链路测试，不得用于数据结论】"}}),
            encoding="utf-8")
        os.utime(mono_json, (1000.0, 1000.0))
        os.utime(bypass, (2000.0, 2000.0))
        mono_bad = _mono_done()
        ck("① 单目质量差：状态栏带「质量 / 不可用」，不再是纯成功",
           "质量" in mono_bad.text and "不可用" in mono_bad.text
           and mono_bad.level == "warn", mono_bad.text[-48:])
        ck("② 单目质量差：说清「仅测试 / 不得用于数据结论」",
           "仅测试" in mono_bad.text and "不得用于数据结论" in mono_bad.text)

        # 质量正常：正式产物比旁路新 -> 必须回到原来那句（不回归、不唠叨）
        mono_json.write_text(json.dumps(
            {"usable": True, "fx": 900.0, "quality": {"rms_px_max": 0.8}}),
            encoding="utf-8")
        os.utime(mono_json, (3000.0, 3000.0))
        mono_ok = _mono_done()
        ck("③ 单目质量正常：仍是原来那句、且不带质量字样（正常路径不回归）",
           mono_ok.text == "内参标定完成，已重新读取标定值（第①步那行会跟着变）"
           and mono_ok.level == "ok", mono_ok.text)
        mono_gui.MONO_CALIB_JSON = real_mono_json

        # ---------------- C：第④步离线三维重建完成 ----------------
        class _StereoSelf:
            def __init__(self):
                self.status = _Status()

            def _offline_quality(self, session):
                return stereo_gui.StereoWindow._offline_quality(self, session)

        def _offline_done(session, exit_code=0):
            me = _StereoSelf()
            stereo_gui.StereoWindow._on_offline_done(
                me, SimpleNamespace(exit_code=exit_code, ok=exit_code == 0),
                str(session))
            return me.status

        def _write_traj(sub: str, verdict: str, *, coverage=None,
                        n_matched=None, effective_frames=None,
                        samples=None) -> Path:
            q = {"verdict": verdict, "grade": "degraded"}
            if n_matched is not None:
                q["n_matched"] = n_matched
            if effective_frames is not None:
                q["effective_frames"] = effective_frames
            if coverage is not None:
                q["coverage"] = coverage
            payload = {"quality": q}
            if samples is not None:
                payload["samples"] = samples
            s = Path(td11) / "sessions" / sub
            (s / "derived").mkdir(parents=True, exist_ok=True)
            (s / "derived" / "traj3d.json").write_text(
                json.dumps(payload), encoding="utf-8")
            return s

        def _samples(total: int, matched: int) -> list:
            return [({"matched": True, "xyz": [0.0, 0.0, 0.0]} if i < matched
                     else {"matched": False}) for i in range(total)]

        for verdict, human in (("detection_quality", "检出质量差"),
                               ("geometry_mismatch", "几何不一致"),
                               ("zero_match", "0 匹配")):
            st = _offline_done(_write_traj(verdict, verdict))
            # 人话必须来自 run_all 那**唯一一份**词表：拼回它认的标记行再解析。
            want_text = "重建完成" + ra.quality_note(f"[质量] verdict={verdict}")
            ck(f"④ 重建 verdict={verdict}：说人话（{human}）+ 仅供参考，且零重复实现",
               st.text == want_text and human in st.text
               and "仅供参考" in st.text and st.level == "warn", st.text)

        st_ok = _offline_done(_write_traj("ok", "ok"))
        ck("⑤ 重建 verdict=ok 但无 coverage：只说「重建完成，需核对轨迹」，"
           "不再宣称「可用于数据结论」",
           st_ok.text == "重建完成，需核对轨迹" and st_ok.level == "ok"
           and "可用于数据结论" not in st_ok.text, st_ok.text)

        # A1：新格式 coverage=low —— verdict=ok 只说明几何守卫没报错，覆盖率仍偏低。
        st_low = _offline_done(_write_traj(
            "low", "ok",
            coverage={"status": "low", "n_matched": 127,
                      "effective_frames": 476, "match_rate": 127 / 476},
            n_matched=127, effective_frames=476))
        ck("⑤b 新格式 coverage=low：警告态，文言「匹配帧覆盖偏低、需复查」+ 127/476",
           st_low.level == "warn" and "匹配帧覆盖偏低" in st_low.text
           and "127/476" in st_low.text and "需复查" in st_low.text
           and "可用于数据结论" not in st_low.text, st_low.text)

        # A1：旧格式（无 coverage 块）只能按样本占比估算，且必须点明「旧格式」。
        st_old_low = _offline_done(_write_traj(
            "old_low", "ok", samples=_samples(40, 10)))
        ck("⑤c 旧格式无 coverage、10/40（25%）<50%：警告态，"
           "点明「旧格式样本占比估算」+ 10/40",
           st_old_low.level == "warn"
           and "旧格式样本占比估算" in st_old_low.text
           and "10/40" in st_old_low.text and "需复查" in st_old_low.text,
           st_old_low.text)

        st_old_ok = _offline_done(_write_traj(
            "old_ok", "ok", samples=_samples(40, 30)))
        ck("⑤d 旧格式 30/40（75%）≥50%：回到中性的「重建完成，需核对轨迹」",
           st_old_ok.text == "重建完成，需核对轨迹"
           and st_old_ok.level == "ok", st_old_ok.text)

        # A1：几何 verdict 优先级高于覆盖率 —— coverage=adequate 不能把
        # geometry_mismatch 翻成"重建完成"。
        st_prio = _offline_done(_write_traj(
            "prio", "geometry_mismatch",
            coverage={"status": "adequate", "n_matched": 300,
                      "effective_frames": 400, "match_rate": 0.75},
            n_matched=300, effective_frames=400))
        ck("⑤e verdict=geometry_mismatch 优先于 coverage=adequate：仍报几何不一致 + 警告",
           st_prio.level == "warn" and "几何不一致" in st_prio.text
           and st_prio.text != "重建完成，需核对轨迹", st_prio.text)

        # A1（补充）：verdict=ok 但 coverage=insufficient_samples —— 有效帧不足，
        # 不能显示成普通完成 / ok，必须警告并点明 n_matched/effective_frames。
        st_insuf = _offline_done(_write_traj(
            "insuf", "ok",
            coverage={"status": "insufficient_samples", "n_matched": 12,
                      "effective_frames": 20, "match_rate": 0.6},
            n_matched=12, effective_frames=20))
        ck("⑤f verdict=ok 但 coverage=insufficient_samples：警告态，"
           "「有效帧样本不足」+ 12/20，不再是普通完成 / ok",
           st_insuf.level == "warn" and "有效帧样本不足" in st_insuf.text
           and "12/20" in st_insuf.text and "暂不能判断覆盖" in st_insuf.text
           and "重建完成" not in st_insuf.text
           and "可用于数据结论" not in st_insuf.text, st_insuf.text)

        # A1（补充）：verdict=ok 但 coverage=zero_match —— 0 匹配必须报出来。
        st_zero = _offline_done(_write_traj(
            "zero", "ok",
            coverage={"status": "zero_match", "n_matched": 0,
                      "effective_frames": 100, "match_rate": 0.0},
            n_matched=0, effective_frames=100))
        ck("⑤g verdict=ok 但 coverage=zero_match：警告态，明确「0匹配」，"
           "不再是普通完成 / ok",
           st_zero.level == "warn" and "0匹配" in st_zero.text
           and "重建完成" not in st_zero.text
           and "可用于数据结论" not in st_zero.text, st_zero.text)

        # A1（补充）：non-ok verdict 仍是最高优先 —— 即便 coverage 是
        # insufficient_samples，也必须报几何结论，不能被"样本不足"盖过去。
        st_prio2 = _offline_done(_write_traj(
            "prio2", "geometry_mismatch",
            coverage={"status": "insufficient_samples", "n_matched": 5,
                      "effective_frames": 10, "match_rate": 0.5},
            n_matched=5, effective_frames=10))
        ck("⑤h non-ok verdict 最高优先：coverage=insufficient_samples 不能盖过"
           "几何不一致",
           st_prio2.level == "warn" and "几何不一致" in st_prio2.text
           and "有效帧样本不足" not in st_prio2.text
           and "0匹配" not in st_prio2.text, st_prio2.text)

        empty_sess = Path(td11) / "sessions" / "empty"
        empty_sess.mkdir()
        st_empty = _offline_done(empty_sess)
        st_fail = _offline_done(Path(td11) / "sessions" / "ok", exit_code=1)
        # 2026-12-16 行为变更：失败/缺产物以前"一个字都不写"（状态条永远停在
        # 「正在解算…」，用户分不清还在跑还是已经炸了）。现在明确报出来，
        # 但**仍不许**把真错误说成「仅供参考」/「重建完成」。
        ck("⑥ 读不到 traj3d.json / 退出码非 0：明确报失败与缺产物，"
           "但不许说成「仅供参考」或「重建完成」",
           "没有读到 traj3d.json" in st_empty.text and st_empty.level == "warn"
           and "解算失败" in st_fail.text and "返回码 1" in st_fail.text
           and st_fail.level == "warn"
           and "仅供参考" not in (st_empty.text + st_fail.text)
           and "重建完成" not in (st_empty.text + st_fail.text),
           f"缺文件={st_empty.text!r} 失败={st_fail.text!r}")

        # 接线判据：回调没接上，上面 ④–⑥ 就变成在验一段没人调的代码
        src_stereo = (ROOT / "apps" / "_gui_stereo.py").read_text(encoding="utf-8")

        def _body(name: str) -> str:
            head = src_stereo.index(f"def {name}(")
            tail = src_stereo.find("\n    def ", head)
            return src_stereo[head:tail if tail != -1 else len(src_stereo)]

        ck("⑦ _start_offline / _start_record 都真接上了 on_done",
           "_on_offline_done" in _body("_start_offline")
           and "_on_record_done" in _body("_start_record"))

        # ---------------- D：录制（放行强制保存的不可用标定）----------------
        st_rec = _Status()
        stereo_gui.StereoWindow._on_record_done(
            SimpleNamespace(status=st_rec),
            SimpleNamespace(exit_code=0), True)
        ck("⑧ 仅测试录制结束：状态栏留「仅测试录制 + 不得用于数据结论」",
           "仅测试" in st_rec.text and "不得用于数据结论" in st_rec.text,
           st_rec.text)
        st_rec2 = _Status()
        stereo_gui.StereoWindow._on_record_done(
            SimpleNamespace(status=st_rec2),
            SimpleNamespace(exit_code=0), False)
        ck("⑨ 正常录制：不动状态条（不无端加一句警告）", st_rec2.text == "")
    finally:
        mono_gui.MONO_CALIB_JSON = real_mono_json
        shutil.rmtree(td11, ignore_errors=True)

    # ------------------------------------------------------------------ #
    # 12. 跨进程任务注册表 + 控制台「正在运行」独立列表（2026-11-18 增）
    # ------------------------------------------------------------------ #
    # 用户报"很多任务在执行的时候没有进入任务管理器……还要单独展示现在正在
    # 运行的任务列表"。根因是 data_manager 是独立进程：它内部的导出、以及
    # 它 Popen 的查看器，父进程的 TaskRunner 一概不知道。本节的判据守的是
    # "账本能跨进程登记 / 坏行不炸面板 / 死 PID 自动消失 / 控制台真有两张表"。
    #
    # 反向自证（字节级改坏→跑→还原）：
    #   _task_registry.register_end 改成 no-op            -> ② 红
    #   _task_registry.pid_alive 改成恒 return True       -> ③ 红
    print("----- 12. 跨进程注册表与实时运行列表 -----")
    import ast
    import json as _json
    import time as _time
    from types import SimpleNamespace

    import apps._task_registry as reg

    td12 = tempfile.mkdtemp(prefix="task_registry_")
    real_registry_path = reg.REGISTRY_PATH
    reg.REGISTRY_PATH = Path(td12) / "_registry.jsonl"

    def _fake_task(pid: int, tid: int, title: str = "外部任务",
                   owner: str = "") -> SimpleNamespace:
        return SimpleNamespace(
            proc=SimpleNamespace(pid=pid), tid=tid, title=title, owner=owner,
            started=_time.time(), ended=None, exit_code=None, stop_reason="")

    try:
        live_key = f"{os.getpid()}-1001"
        reg.register_start(_fake_task(os.getpid(), 1001, "数据管理导出",
                                      "data_manager"), source="data_manager")
        got = reg.external_running()
        ck("① registry 写 start 后 external_running() 能看到，key 含 PID",
           any(r.get("key") == live_key
               and r.get("title") == "数据管理导出" for r in got),
           f"实际 keys={[r.get('key') for r in got]}")

        reg.register_end(_fake_task(os.getpid(), 1001, "数据管理导出",
                                    "data_manager"), source="data_manager")
        got = reg.external_running()
        ck("② 写 end 后不再出现在 external_running()",
           all(r.get("key") != live_key for r in got))

        dead_key = "999999-1002"
        reg.register_start(_fake_task(999999, 1002, "死掉的进程"),
                           source="data_manager")
        got = reg.external_running()
        ck("③ 死 PID(999999) 写的 start 不出现（PID 探活生效）",
           all(r.get("key") != dead_key for r in got),
           f"实际 keys={[r.get('key') for r in got]}")

        # 坏 JSON 行夹在有效记录之间：不能抛异常，也不能吞掉好记录
        good_key = f"{os.getpid()}-1003"
        reg.register_start(_fake_task(os.getpid(), 1003, "好记录"),
                           source="data_manager")
        with reg.REGISTRY_PATH.open("a", encoding="utf-8") as fh:
            fh.write("{这不是合法 JSON\n")
            fh.flush()
        try:
            got = reg.external_running()
            bad_ok = any(r.get("key") == good_key for r in got)
        except Exception as exc:                           # noqa: BLE001
            bad_ok, got = False, [f"抛异常 {exc}"]
        ck("④ 一行坏 JSON 不让 external_running() 抛异常、好记录照旧可见",
           bad_ok, f"实际 keys={[r.get('key') for r in got]}")

        # 真起一个 runner 任务：start 必须同步写进账本，且带 owner
        runner12 = tr.TaskRunner(root=None, on_log=lambda _s: None,
                                 log_dir=Path(td12) / "runner_logs")
        t12 = runner12.start([py, "-c", "print('registry')"],
                             "注册表自测", owner="x")
        rows12 = []
        # 第④条故意留了一行坏 JSON —— 这里也必须逐行容错，不能让一条脏
        # 记录把第⑤条判据连累成"假红"。
        for line in reg.REGISTRY_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows12.append(_json.loads(line))
            except ValueError:
                continue
        ck("⑤ TaskRunner.start(owner='x') 在 registry 里留下 start 记录",
           any(r.get("op") == "start" and r.get("owner") == "x"
               and r.get("source") == "runner" for r in rows12))
        deadline = time.monotonic() + 15
        while t12.running and time.monotonic() < deadline:
            runner12.pump_once()
            time.sleep(0.03)
        runner12.pump_once()

        # AST：控制台确实有独立的「正在运行」Treeview，且 refresh 真去读账本
        console_src = (ROOT / "apps" / "_gui_console.py").read_text(
            encoding="utf-8")
        c_tree = ast.parse(console_src)
        c_cls = next(n for n in c_tree.body
                     if isinstance(n, ast.ClassDef) and n.name == "ConsoleWindow")
        c_init = next(n for n in c_cls.body
                      if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                      and n.name == "__init__")
        c_refresh = next(n for n in c_cls.body
                         if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and n.name == "refresh")
        run_heights = []
        for node in ast.walk(c_init):
            if (isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Attribute) and t.attr == "run_tree"
                            for t in node.targets)
                    and isinstance(node.value, ast.Call)):
                for kw in node.value.keywords:
                    if (kw.arg == "height" and isinstance(kw.value, ast.Constant)
                            and isinstance(kw.value.value, int)):
                        run_heights.append(kw.value.value)
        ck("⑥a 控制台有独立的「正在运行」Treeview（height=4）",
           run_heights == [4], f"实际 heights={run_heights}")
        ext_calls = [n for n in ast.walk(c_refresh)
                     if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Attribute)
                     and n.func.attr == "external_running"]
        ck("⑥b ConsoleWindow.refresh() 调用了 external_running()",
           bool(ext_calls))
        lf_texts = []
        for node in ast.walk(c_init):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "LabelFrame"):
                for kw in node.keywords:
                    if (kw.arg == "text" and isinstance(kw.value, ast.Constant)
                            and isinstance(kw.value.value, str)):
                        lf_texts.append(kw.value.value)
        ck("⑥c 「正在运行」+「全部任务」两区都在，旧全表没被替换掉",
           any("正在运行" in t for t in lf_texts)
           and "全部任务" in lf_texts, f"实际={lf_texts}")
        ck("⑥d 窗口 1100x780 / minsize(760,520) 不变、日志 14→10",
           'self.geometry("1100x780")' in console_src
           and "self.minsize(760, 520)" in console_src
           and "tk.Text(logbox, height=10" in console_src)

        # AST：data_manager 两处导出都成对称的 start/end 对（finally 也算）
        dm_src = (ROOT / "apps" / "data_manager.py").read_text(encoding="utf-8")
        dm_tree = ast.parse(dm_src)
        dm_cls = next(n for n in dm_tree.body
                      if isinstance(n, ast.ClassDef) and n.name == "DataManager")
        for fn_name in ("start_export", "_export_motion_pair"):
            fn = next(n for n in dm_cls.body
                      if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                      and n.name == fn_name)
            names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
            ck(f"⑦ {fn_name} 体内有 register_start + register_end",
               "register_start" in names and "register_end" in names,
               f"实际命中={sorted(names & {'register_start', 'register_end'})}")

        # ⑧ end 去重：真实事故是 stop() 确认停掉写一次 end、读线程发现
        # 进程退出又写一次 —— 同一个 key 两条 end，账本无限膨胀且"被停
        # 两次"是假语义。第④条留了坏 JSON，这里同样逐行容错。
        dup_key = f"{os.getpid()}-1004"
        dup = _fake_task(os.getpid(), 1004, "end 去重")
        reg.register_start(dup, source="data_manager")
        reg.register_end(dup, source="data_manager")
        reg.register_end(dup, source="data_manager")
        end_rows = []
        for line in reg.REGISTRY_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = _json.loads(line)
            except ValueError:
                continue
            if (isinstance(row, dict) and row.get("key") == dup_key
                    and row.get("op") == "end"):
                end_rows.append(row)
        ck("⑧ 同一 key 连续两次 register_end 只留一条 end（账本不膨胀）",
           len(end_rows) == 1, f"实际 {len(end_rows)} 条 end")

        # ⑨ PID 复用守卫：started 是账面启动时间，进程创建时间晚太多说明
        # 这个 PID 已经被 OS 回收给了别的进程（幽灵任务就是这么留下的）。
        started_now = _time.time()
        ck("⑨ pid_alive(started=now) 认活；started=now-86400 在 Windows 上判复用",
           reg.pid_alive(os.getpid(), started=started_now) is True
           and (os.name != "nt"
                or reg.pid_alive(os.getpid(),
                                 started=_time.time() - 86400.0) is False))

        # ⑩ external_history 把"进程没了但没写 end"的 start 补成 end。
        # register_start 写死 time.time()，所以"旧 started"只能直接追加一行。
        reg.register_start(_fake_task(999999, 1006, "幽灵查看器",
                                      "data_manager"), source="data_manager")
        stale_key = f"{os.getpid()}-1007"
        stale_row = {
            "key": stale_key, "op": "start", "pid": os.getpid(), "tid": 1007,
            "title": "PID 复用", "owner": "data_manager",
            "started": _time.time() - 86400.0, "ended": None,
            "exit_code": None, "stop_reason": None, "source": "data_manager",
        }
        with reg.REGISTRY_PATH.open("a", encoding="utf-8") as fh:
            fh.write(_json.dumps(stale_row) + "\n")
        hist_by_key = {r.get("key"): r for r in reg.external_history()}

        def _ghost_end(row) -> bool:
            return (row is not None and row.get("op") == "end"
                    and row.get("alive") is False
                    and row.get("ended") is None
                    and row.get("stop_reason") == "exited_unrecorded")

        ck("⑩ external_history 把死 PID / PID 复用且没写 end 的 start 当 end",
           _ghost_end(hist_by_key.get("999999-1006"))
           and (os.name != "nt" or _ghost_end(hist_by_key.get(stale_key))))

        # ⑪ 数据管理查看器：按 viewer.pid 记账，退出/关窗都写回 end。
        # 用轻量 dummy 跑方法体，不造真 Tk 窗口（CI 也能跑）。
        from apps.data_manager import DataManager

        ck("⑪a _registry_task(pid=...) 用传入 PID 而非数据管理自己的 PID",
           DataManager._registry_task(SimpleNamespace(), 1005, "x",
                                      pid=42424).proc.pid == 42424
           and 42424 != os.getpid())

        def _rows_for(key: str) -> list[dict]:
            rows = []
            for line in reg.REGISTRY_PATH.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = _json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("key") == key:
                    rows.append(row)
            return rows

        def _fake_proc(pid: int, first_rc, then_rc):
            state = {"calls": 0, "terminated": False}

            def poll():
                state["calls"] += 1
                return first_rc if state["calls"] == 1 else then_rc

            def terminate():
                state["terminated"] = True

            return SimpleNamespace(pid=pid, poll=poll, terminate=terminate,
                                   _state=state)

        p1 = _fake_proc(54321, None, 0)
        t1 = _fake_task(54321, 1008, "查看器A", "data_manager")
        reg.register_start(t1, source="data_manager")
        dm1 = SimpleNamespace(_viewer_procs=[p1], _viewer_tasks={id(p1): t1})
        DataManager._reap_viewers(dm1)
        reap_running = (len(dm1._viewer_procs) == 1
                        and not any(r.get("op") == "end"
                                    for r in _rows_for("54321-1008")))
        DataManager._reap_viewers(dm1)
        ends1 = [r for r in _rows_for("54321-1008") if r.get("op") == "end"]
        reap_done = (not dm1._viewer_procs and len(ends1) == 1
                     and ends1[0].get("exit_code") == 0)
        ck("⑪b _reap_viewers：活着时留着，退出后移除并写 end",
           reap_running and reap_done)

        p2 = _fake_proc(54322, None, None)
        t2 = _fake_task(54322, 1009, "查看器B", "data_manager")
        reg.register_start(t2, source="data_manager")
        dm2 = SimpleNamespace(_viewer_procs=[p2], _viewer_tasks={id(p2): t2})
        DataManager._terminate_viewers(dm2)
        ends2 = [r for r in _rows_for("54322-1009") if r.get("op") == "end"]
        ck("⑪c _terminate_viewers：terminate 活进程并写 data_manager_closed",
           p2._state["terminated"] and not dm2._viewer_procs
           and len(ends2) == 1
           and ends2[0].get("stop_reason") == "data_manager_closed")

        # ⑫ 账本尾行写到一半被杀：**没有结尾换行**。直接追加会把下一条记录
        # 粘进坏行，两条一起不可读 —— 新任务从此在管理器里消失（2026-12-14
        # 实测：`{"key": "1-1", "op": "sta` + 下一条 start 后，external_running
        # 里查不到新 key）。修复是追加前只在"上一行没写完"时补换行。
        trunc_key = f"{os.getpid()}-1010"
        with reg.REGISTRY_PATH.open("a", encoding="utf-8") as fh:
            fh.write('{"key": "truncated", "op": "sta')      # 故意不带 \n
        reg.register_start(_fake_task(os.getpid(), 1010, "半截行之后"),
                           source="data_manager")
        trunc_rows = _rows_for(trunc_key)
        ck("⑫ 尾行写到一半（无换行）时，下一条 start 仍完整可读（不被粘进坏行）",
           len(trunc_rows) == 1 and trunc_rows[0].get("op") == "start",
           f"实际 {len(trunc_rows)} 条")
        ck("⑫b 修复没有把新记录藏起来：external_running 能看到它",
           any(r.get("key") == trunc_key for r in reg.external_running()),
           f"keys={[r.get('key') for r in reg.external_running()][-4:]}")

        # ⑬ 账本目录不存在 / 读失败：不能抛异常，写的时候自己建目录。
        missing_reg = Path(td12) / "no_such_dir" / "deeper" / "_registry.jsonl"
        reg.REGISTRY_PATH = missing_reg
        try:
            empty_read = reg.external_running()
            reg.register_start(_fake_task(os.getpid(), 1011, "自动建目录"),
                               source="data_manager")
            created = missing_reg.is_file()
            visible = any(r.get("key") == f"{os.getpid()}-1011"
                          for r in reg.external_running())
        except Exception as exc:                           # noqa: BLE001
            empty_read, created, visible = [exc], False, False
        ck("⑬ 账本目录不存在：读返回空、写自动建目录，且新记录可见",
           empty_read == [] and created and visible,
           f"read={empty_read!r} created={created} visible={visible}")
        reg.REGISTRY_PATH = Path(td12) / "_registry.jsonl"
    finally:
        reg.REGISTRY_PATH = real_registry_path
        shutil.rmtree(td12, ignore_errors=True)

    # ------------------------------------------------------------------ #
    # 13. AST：GUI 可达的 subprocess 调用一律无窗口（2026-12-07 Track B）
    # ------------------------------------------------------------------ #
    # 用户报"打开相机管理先跳黑终端再出界面"。根因不是一个漏写的 flags，
    # 而是同一个决定散落在十几个调用点 —— 今天补了、明天新加一处又漏。
    # 这里把"每个 GUI 可达的 subprocess 调用都必须带无窗口参数"变成 AST
    # 判据：谁再加一处裸 subprocess.run/Popen，这条当场红。
    print("----- 13. AST：GUI 可达 subprocess 一律无窗口 -----")
    import ast as _ast

    _NOWIN_TOKENS = ("CREATE_NO_WINDOW", "0x08000000",
                     "no_window_kwargs", "_no_console")
    # 显式白名单，理由必须写清 —— 不允许"没扫到"冒充"豁免"。
    _NOWIN_EXEMPT = {
        "apps/cli_main.py": "交互式控制台 CLI，本来就该有窗口",
        "apps/_open_in_explorer.py": "explorer/open/xdg-open 文件关联，不是控制台程序",
        "apps/setup_env.py": "开发者命令行环境安装工具",
        "apps/tools/make_clean_bundle.py": "开发者命令行打包工具",
        "apps/tools/gui_clickthrough.py": "开发者桌面走查工具，非用户 GUI 路径",
        "apps/run_all.py": "只由 TaskRunner 以 CREATE_NO_WINDOW 启动，整棵子进程树无控制台；且不在 Track B 所有权内",
    }

    def _seg(src: str, node: _ast.AST) -> str:
        return _ast.get_source_segment(src, node) or ""

    def _has_nowin(call: _ast.Call, fn: _ast.AST, src: str) -> bool:
        if any(t in _seg(src, call) for t in _NOWIN_TOKENS):
            return True
        # flags / kw / spawn_kw 在**同一个函数体**里赋值也算：真实代码
        # 大量采用 ``**no_window_kwargs()`` / ``kw.update(...)`` 的写法。
        for node in _ast.walk(fn):
            if isinstance(node, (_ast.Assign, _ast.AugAssign)):
                if any(t in _seg(src, node.value) for t in _NOWIN_TOKENS):
                    return True
            # ``kw.update(no_window_kwargs(...))`` 这类写法没有赋值语句，
            # 标志藏在 update() 的参数里 —— 同样算数。
            if isinstance(node, _ast.Call) and node is not call:
                if any(t in _seg(src, node) for t in _NOWIN_TOKENS):
                    return True
        return False

    bad13: list[str] = []
    checked13 = 0
    for _d in ("apps", "src"):
        for _p in sorted((ROOT / _d).rglob("*.py")):
            _rel = _p.relative_to(ROOT).as_posix()
            if _rel in _NOWIN_EXEMPT:
                continue
            _src = _p.read_text(encoding="utf-8", errors="replace")
            _tree = _ast.parse(_src)
            for _fn in _ast.walk(_tree):
                if not isinstance(_fn, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                    continue
                for _node in _ast.walk(_fn):
                    if not isinstance(_node, _ast.Call):
                        continue
                    _f = _node.func
                    if not (isinstance(_f, _ast.Attribute)
                            and isinstance(_f.value, _ast.Name)
                            and _f.value.id == "subprocess"):
                        continue
                    if _f.attr not in ("run", "Popen", "call", "check_output",
                                       "check_call", "getoutput"):
                        continue
                    checked13 += 1
                    if not _has_nowin(_node, _fn, _src):
                        bad13.append(f"{_rel}:{_node.lineno} {_f.attr}")
    ck("① AST：GUI 可达 subprocess 调用全部带无窗口参数",
       not bad13, f"扫 {checked13} 处，漏 {len(bad13)}：{bad13[:6]}")
    ck("② 白名单每一条都写明理由（不是漏扫）",
       bool(_NOWIN_EXEMPT) and all(_NOWIN_EXEMPT.values()))

    helper_src = (ROOT / "src" / "sphere_tracker" / "camera_registry.py").read_text(
        encoding="utf-8")
    helper_fn = next(
        (n for n in _ast.walk(_ast.parse(helper_src))
         if isinstance(n, _ast.FunctionDef) and n.name == "no_window_kwargs"), None)
    helper_body = _seg(helper_src, helper_fn) if helper_fn is not None else ""
    ck("③ 共享 helper 同时给 creationflags 与 STARTUPINFO/SW_HIDE（GUI 窗口照常显示）",
       all(t in helper_body for t in ("CREATE_NO_WINDOW", "startupinfo",
                                      "STARTF_USESHOWWINDOW", "SW_HIDE")))
    _reuse = ("apps/_task_runner.py", "apps/cameras_dialog.py", "apps/data_manager.py",
              "apps/_gui_app.py", "apps/tools/build_sbom.py",
              "apps/tools/gui_walkthrough.py", "src/stereo/sessions.py")
    _not_reused = [rel for rel in _reuse
                   if "no_window_kwargs" not in (ROOT / rel).read_text(encoding="utf-8")]
    ck("④ 原先漏 flags 的调用点全部复用共享 helper（不是各写一份）",
       not _not_reused, f"未复用={_not_reused}")

    # ------------------------------------------------------------------ #
    # 14. 进程内行动任务生命周期（2026-12-07 Track B）
    # ------------------------------------------------------------------ #
    # "任务执行了，管理器里完全没有记录"的根因：枚举/预览/绑定/导出都在
    # GUI 进程内做，以前只有 TaskRunner 的子进程会写账本。这里钉住 action
    # 从 start 到 end 的完整语义：同 PID 不撞车、结束码精确、重复 end 幂等、
    # 崩溃进程的 action 会被 reaper 收掉而当前 GUI 的不会被误杀。
    print("----- 14. 进程内行动任务生命周期 -----")
    import os as _os14

    def _rows14(key: str) -> list[dict]:
        try:
            lines = reg.REGISTRY_PATH.read_text(encoding="utf-8",
                                                errors="replace").splitlines()
        except OSError:
            return []
        out: list[dict] = []
        for line in lines:
            try:
                rec = _json.loads(line)
            except (ValueError, TypeError):
                continue
            if isinstance(rec, dict) and rec.get("key") == key:
                out.append(rec)
        return out

    h_a = reg.register_action_start("自测-枚举相机", owner="cameras",
                                    source="cameras", meta={"kind": "camera_enum"})
    h_b = reg.register_action_start("自测-预览 #0", owner="cameras",
                                    source="cameras", meta={"kind": "camera_preview"})
    running14 = {r.get("key"): r for r in reg.external_running()}
    ck("① 同一 PID 的两个 action key 不撞车（A<seq> 唯一）",
       h_a["key"] != h_b["key"]
       and h_a["key"].startswith(f"{_os14.getpid()}-A")
       and h_b["key"].startswith(f"{_os14.getpid()}-A"))
    ck("② start 后两条都在 running，且标记为 kind=action",
       all(running14.get(h["key"], {}).get("kind") == "action"
           for h in (h_a, h_b)))

    reg.register_action_end(h_a, exit_code=3, stop_reason="user_stop",
                            status="已停止")
    running14 = {r.get("key"): r for r in reg.external_running()}
    hist14 = {r.get("key"): r for r in reg.external_history(limit=500)}
    ck("③ end 后离开 running、进 history，退出码/状态精确",
       h_a["key"] not in running14
       and hist14.get(h_a["key"], {}).get("exit_code") == 3
       and hist14.get(h_a["key"], {}).get("status") == "已停止")
    reg.register_action_end(h_a, exit_code=0)
    ck("④ 同一 key 重复 end 幂等（账本只有一条 end）",
       sum(1 for r in _rows14(h_a["key"]) if r.get("op") == "end") == 1)

    with reg.track_action("自测-保存设置", owner="cameras", source="cameras") as h_ok:
        pass
    ck("⑤ track_action 成功路径写 end / exit_code=0",
       any(r.get("op") == "end" and r.get("exit_code") == 0
           for r in _rows14(h_ok["key"])))
    try:
        with reg.track_action("自测-失败操作", owner="cameras",
                              source="cameras") as h_bad:
            raise ValueError("boom")
    except ValueError:
        pass
    else:
        h_bad = {}
    _bad_end = [r for r in _rows14(h_bad.get("key", "")) if r.get("op") == "end"]
    ck("⑥ track_action 异常路径写 exit_code=1 + exception，且异常照常抛出",
       bool(_bad_end) and _bad_end[0].get("exit_code") == 1
       and _bad_end[0].get("stop_reason") == "exception")

    fired14: list[bool] = []

    def _cancel14() -> bool:
        fired14.append(True)
        return True

    h_cancel = reg.register_action_start("自测-可中断", owner="hub",
                                         source="hub", cancel_callback=_cancel14)
    ck("⑦ 只有给了 cancel_callback 的 action 才能被中断",
       reg.request_action_cancel(h_cancel["key"]) and fired14 == [True]
       and not reg.request_action_cancel(h_b["key"]))
    reg.register_action_end(h_cancel, exit_code=0)
    ck("⑧ 结束后 cancel 失效（不会谎报还能中断）",
       not reg.request_action_cancel(h_cancel["key"]))

    dead_key = "999999-A777001"
    reg.REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with reg.REGISTRY_PATH.open("a", encoding="utf-8") as fh:
        fh.write(_json.dumps({
            "key": dead_key, "op": "start", "pid": 999999, "tid": "A777001",
            "kind": "action", "title": "崩溃 GUI 的行动任务", "owner": "hub",
            "started": time.time() - 86400.0, "ended": None, "exit_code": None,
            "stop_reason": None, "source": "hub", "host_pid": 999999,
            "meta": {}, "cancelable": False,
        }) + "\n")
    hist14 = {r.get("key"): r for r in reg.external_history(limit=500)}
    ck("⑨ 宿主 PID 死掉的 action 被 reaper 补成 end（exited_unrecorded）",
       hist14.get(dead_key, {}).get("op") == "end"
       and hist14.get(dead_key, {}).get("alive") is False
       and hist14.get(dead_key, {}).get("stop_reason") == "exited_unrecorded")

    old_key = f"{_os14.getpid()}-A777002"
    with reg.REGISTRY_PATH.open("a", encoding="utf-8") as fh:
        fh.write(_json.dumps({
            "key": old_key, "op": "start", "pid": _os14.getpid(),
            "tid": "A777002", "kind": "action", "title": "当前 GUI 的旧 action",
            "owner": "hub", "started": time.time() - 86400.0, "ended": None,
            "exit_code": None, "stop_reason": None, "source": "hub",
            "host_pid": _os14.getpid(), "meta": {}, "cancelable": False,
        }) + "\n")
    hist14 = {r.get("key"): r for r in reg.external_history(limit=500)}
    running14 = {r.get("key"): r for r in reg.external_running()}
    ck("⑩ 当前 GUI 进程的旧 action 不被 PID 复用守卫误杀",
       hist14.get(old_key, {}).get("op") == "start"
       and hist14.get(old_key, {}).get("alive") is True
       and old_key in running14)
    _stamp_a = reg.registry_stamp()
    reg.register_action_start("自测-时间戳", owner="hub", source="hub")
    ck("⑪ registry_stamp() 随账本写入变化（控制台据此自动刷新）",
       reg.registry_stamp() != _stamp_a)

    # ------------------------------------------------------------------ #
    # 15. 端到端：行动任务进账本，并渲染进 ConsoleWindow 的两张表
    # ------------------------------------------------------------------ #
    print("----- 15. 端到端：账本 → 控制台两张表 -----")

    def _body15(rel: str, name: str) -> str:
        text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
        tree15 = _ast.parse(text)
        node = next((n for n in _ast.walk(tree15)
                     if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef))
                     and n.name == name), None)
        return _ast.get_source_segment(text, node) if node is not None else ""

    _wire15 = [
        ("apps/cameras_dialog.py", "_refresh_devices", ("register_action_start",)),
        ("apps/cameras_dialog.py", "_open_preview", ("register_action_start",)),
        ("apps/cameras_dialog.py", "_preview_worker", ("register_action_end",)),
        ("apps/cameras_dialog.py", "_set_role", ("track_action",)),
        ("apps/cameras_dialog.py", "_mark_ignored", ("track_action",)),
        ("apps/cameras_dialog.py", "_unmark_ignored", ("track_action",)),
        ("apps/cameras_dialog.py", "_save_settings", ("track_action",)),
        ("apps/cameras_dialog.py", "_run_autobind", ("register_start", "register_end")),
        ("apps/data_manager.py", "refresh", ("track_action",)),
        ("apps/data_manager.py", "_open_trash", ("track_action",)),
        ("apps/data_manager.py", "_clean_selected", ("track_action",)),
        ("apps/_gui_app.py", "_open_cameras", ("track_action",)),
        ("apps/_gui_app.py", "_open_data_manager", ("track_action",)),
        ("apps/_gui_app.py", "_open_viewer", ("track_action",)),
        ("apps/_gui_app.py", "_run_startup_checks", ("track_action",)),
        # Track B2：单目 / 双目 / 数据管理的进程内动作
        ("apps/_gui_mono.py", "_pick_seed", ("track_action",)),
        ("apps/_gui_mono.py", "_open_cameras", ("track_action",)),
        ("apps/_gui_mono.py", "_start_device_enum",
         ("register_action_start", "register_action_end")),
        ("apps/_gui_mono.py", "_load_mono_calib_file", ("track_action",)),
        ("apps/_gui_mono.py", "_open_frames_dir", ("track_action",)),
        ("apps/_gui_stereo.py", "_open_cameras", ("track_action",)),
        ("apps/_gui_stereo.py", "_open_device90_capture_dialog", ("track_action",)),
        ("apps/_gui_stereo.py", "_pick_mono_intrinsics_file", ("track_action",)),
        ("apps/_gui_stereo.py", "_reload_state", ("track_action",)),
        ("apps/_gui_stereo.py", "_pick_session", ("track_action",)),
        ("apps/_gui_stereo.py", "_set_session", ("track_action",)),
        ("apps/_gui_stereo.py", "_start_seed", ("track_action",)),
        ("apps/_gui_stereo.py", "_open_bench", ("track_action",)),
        ("apps/_gui_stereo.py", "_reshoot_chain_stage", ("track_action",)),
        ("apps/data_manager.py", "_after_collections_change", ("track_action",)),
        ("apps/data_manager.py", "_open_session_in_explorer", ("track_action",)),
        ("apps/data_manager.py", "_open_trash", ("track_action",)),
        ("apps/data_manager.py", "_clean_selected", ("track_action",)),
        ("apps/data_manager.py", "_edit_selected", ("track_action",)),
        ("apps/data_manager.py", "choose_root", ("track_action",)),
        ("apps/data_manager.py", "open_output_folder", ("track_action",)),
    ]
    _missing_wire = [
        f"{rel}:{name}({'+'.join(toks)})"
        for rel, name, toks in _wire15
        if not (b15 := _body15(rel, name)) or not all(t in b15 for t in toks)
    ]
    ck("① 相机管理 / 数据管理 / 门厅 / 单目 / 双目的真实动作都接进注册表（AST）",
       not _missing_wire, f"缺={_missing_wire}")

    acts15: list[tuple[str, dict]] = []
    h_enum = reg.register_action_start("枚举相机设备", owner="cameras",
                                       source="cameras",
                                       meta={"trigger": "manual_or_initial"})
    acts15.append(("枚举相机设备", h_enum))
    h_prev = reg.register_action_start("预览 #0 相机", owner="cameras",
                                       source="cameras",
                                       meta={"kind": "camera_preview"})
    reg.register_action_end(h_prev, exit_code=0, status="出图")
    acts15.append(("预览 #0 相机", h_prev))
    for title, owner in (("分配角色 left", "cameras"),
                         ("扫描会话列表", "data_manager"),
                         ("导出会话", "data_manager"),
                         ("打开 3D 查看器", "data_manager"),
                         ("相机管理", "hub")):
        with reg.track_action(title, owner=owner, source=owner) as h15:
            acts15.append((title, h15))
    fired15: list[bool] = []

    def _cancel15() -> bool:
        fired15.append(True)
        return True

    h_cancel = reg.register_action_start("可中断行动", owner="cameras",
                                         source="cameras",
                                         cancel_callback=_cancel15)
    acts15.append(("可中断行动", h_cancel))

    with tempfile.TemporaryDirectory(prefix="task_e2e_",
                                     ignore_cleanup_errors=True) as td15:
        runner15 = tr.TaskRunner(root=None, on_log=lambda _s: None,
                                 log_dir=Path(td15))
        t15 = runner15.start([py, "-c", "print('e2e')"],
                             "自测-E2E-子进程", owner="hub")
        pump_until([t15])

    class _Tree15:
        def __init__(self):
            self.rows: list[tuple[str, tuple]] = []
            self._sel: tuple[str, ...] = ()

        def get_children(self):
            return [iid for iid, _ in self.rows]

        def delete(self, iid):
            self.rows = [(k, v) for k, v in self.rows if k != iid]

        def insert(self, parent, index, iid=None, values=()):
            self.rows.append((str(iid), tuple(values)))

        def exists(self, iid):
            return any(k == str(iid) for k, _ in self.rows)

        def selection(self):
            return self._sel

        def selection_set(self, *args):
            self._sel = tuple(str(a) for a in args if a)

    class _LF15:
        def __init__(self):
            self.text = ""

        def configure(self, **kw):
            if "text" in kw:
                self.text = str(kw["text"])

    class _Tasks15:
        def __init__(self, tasks):
            self._tasks = list(tasks)

        def tasks(self):
            return self._tasks

        def running(self):
            return [t for t in self._tasks if t.running]

        def external_running(self):
            return reg.external_running()

        def external_history(self):
            return reg.external_history(limit=500)

        def stop(self, task, graceful=True):
            return True

        def stop_all(self, graceful=True):
            return 0

    class _Console15:
        # 真跑 ConsoleWindow 的方法体，只是用轻量替身代替 Tk 控件
        refresh = gc.ConsoleWindow.refresh
        _fill_running = gc.ConsoleWindow._fill_running
        _stop_selected = gc.ConsoleWindow._stop_selected

        def __init__(self, tasks):
            self.app = SimpleNamespace(tasks=_Tasks15(tasks))
            self.tree = _Tree15()
            self.run_tree = _Tree15()
            self._run_lf = _LF15()
            self.lines: list[str] = []

        def _selected_tid(self):
            return None

        def _selected_ext_key(self):
            sel = self.tree.selection()
            iid = str(sel[0]) if sel else ""
            return iid[4:] if iid.startswith("ext-") else None

        def _append(self, text):
            self.lines.append(str(text))

    console = _Console15([t15])
    console.refresh()
    all_rows = {iid: vals for iid, vals in console.tree.rows}
    run_rows = {iid: vals for iid, vals in console.run_tree.rows}
    missing15 = [title for title, h in acts15 if f"ext-{h['key']}" not in all_rows]
    ck("② 每个行动任务都进账本并出现在「全部任务」表",
       not missing15, f"缺={missing15}")
    ck("③ 结束任务带返回码/状态（不是一片空白）",
       any("出图" in str(v[4]) or "完成" in str(v[4])
           for v in all_rows.values()))
    ck("④ 仍在跑的行动任务出现在「正在运行」表且状态=运行中",
       h_enum["key"] in run_rows and run_rows[h_enum["key"]][4] == "运行中")
    ck("⑤ TaskRunner 子进程照旧进主表（本进程 Task 行不丢）",
       str(t15.tid) in all_rows)
    ck("⑥「正在运行」标题带计数", "正在运行" in console._run_lf.text)

    console.tree._sel = (f"ext-{h_cancel['key']}",)
    console._stop_selected()
    ck("⑦ 可中断行动：点「中断」真调用 cancel 回调、不谎报",
       fired15 == [True] and any("已请求中断" in s for s in console.lines))
    console.tree._sel = (f"ext-{h_prev['key']}",)
    console._stop_selected()
    ck("⑧ 瞬时/已结束任务：如实说「不可中断」",
       any("不可中断" in s for s in console.lines))

    reg.register_action_end(h_enum, exit_code=0, status="完成")
    reg.register_action_end(h_cancel, exit_code=0, status="已停止")
    console.refresh()
    run_ids = {iid for iid, _ in console.run_tree.rows}
    all_ids = {iid for iid, _ in console.tree.rows}
    ck("⑨ 行动任务结束后离开「正在运行」，但「全部任务」仍留痕",
       h_enum["key"] not in run_ids and f"ext-{h_enum['key']}" in all_ids)

    # ------------------------------------------------------------------ #
    # 16. Track B2：真调单目/双目/数据管理的动作方法，验账本 + 控制台渲染
    # ------------------------------------------------------------------ #
    # 第 15 节钉的是"接线形状"（AST）。这里再往前走一步：用轻量替身**真跑**
    # 那些不经过 TaskRunner 的方法体，看 start/end 两行是否真的落进账本、
    # owner/source 是否精确、以及 ConsoleWindow 是否真把它们画出来。
    # 任何一处把 track_action 删掉，下面②–⑫会当场红。
    print("----- 16. 真实动作：单目 / 双目 / 数据管理 → 账本 → 控制台 -----")
    import queue as _q16
    import unittest.mock as _mock16

    from apps import _gui_mono as _gm16
    from apps import _gui_stereo as _gs16
    from apps import cameras_dialog as _cd16
    from apps import cleanup_dialog as _cleanup16
    from apps import data_manager as _dm16
    from apps import _stale as _stale16
    from apps.tools import capture_board as _cb16

    _td16 = tempfile.mkdtemp(prefix="track_b2_actions_")
    _status16 = SimpleNamespace(set_status=lambda *_a, **_k: None)

    def _latest16(title: str) -> dict | None:
        return next((r for r in reg.external_history(limit=500)
                     if r.get("title") == title and r.get("kind") == "action"),
                    None)

    def _lifecycle16(title: str) -> tuple[dict | None, dict | None]:
        item = _latest16(title)
        if item is None:
            return None, None
        rows = reg._rows_for_key(item["key"])
        return (next((r for r in rows if r.get("op") == "start"), None),
                next((r for r in rows if r.get("op") == "end"), None))

    _ok16: list[tuple[str, dict | None, dict | None, str, str]] = []

    def _check_lifecycle16(label: str, title: str, owner: str,
                           source: str) -> None:
        a, b = _lifecycle16(title)
        _ok16.append((label, a, b, owner, source))
        ck(label, bool(a and b)
           and a.get("owner") == owner and a.get("source") == source
           and b.get("exit_code") == 0,
           f"start={bool(a)} end={bool(b)}")

    # ---- 单目：打开帧文件夹 / 相机管理 / 点选种子（提前返回）/ 后台枚举 ----
    with _mock16.patch.object(_gm16._actions, "current_mono_dir",
                              return_value=Path(_td16)), \
            _mock16.patch("os.startfile", create=True):

        class _MonoFrames16:
            _open_frames_dir = _gm16.MonoWindow._open_frames_dir
            status = _status16

        _MonoFrames16()._open_frames_dir()
    _check_lifecycle16("② 单目「打开帧文件夹」写 start+end",
                       "打开帧文件夹（单目）", "mono", "mono")

    with _mock16.patch.object(_cd16, "open_cameras") as _cam_mono16:
        class _MonoCam16:
            _open_cameras = _gm16.MonoWindow._open_cameras

            def __init__(self):
                self.status = _status16
                self._refresh_state = lambda: None

        _MonoCam16()._open_cameras()
    ck("③ 单目「相机管理」真调用了对话框", _cam_mono16.call_count == 1)
    _check_lifecycle16("④ 单目「相机管理」写 start+end",
                       "相机管理（单目）", "mono", "mono")

    class _MonoPick16:
        _pick_seed = _gm16.MonoWindow._pick_seed

        def __init__(self):
            self.status = _status16

        def _clip_path(self):
            return None                      # 走"没有视频"的提前返回分支

    _MonoPick16()._pick_seed()
    _check_lifecycle16("⑤ 单目「点选种子」提前返回也写 start+end",
                       "点选单目种子球心", "mono", "mono")

    with _mock16.patch.object(_gm16, "enumerate_devices",
                              return_value=([], "stub")), \
            _mock16.patch.object(_gm16, "store_devices_cache"):

        class _MonoEnum16:
            _start_device_enum = _gm16.MonoWindow._start_device_enum

            def __init__(self):
                self._enum_queue: _q16.Queue = _q16.Queue()
                self.after = lambda *_a: None
                self._poll_device_enum = lambda: None

        _MonoEnum16()._start_device_enum()
        _deadline16 = time.monotonic() + 10.0
        _item16 = _latest16("后台枚举相机（单目）")
        while (time.monotonic() < _deadline16
               and (_item16 is None or _item16.get("op") != "end")):
            time.sleep(0.02)
            _item16 = _latest16("后台枚举相机（单目）")
    _check_lifecycle16("⑥ 单目「后台枚举相机」工作线程收尾写 end",
                       "后台枚举相机（单目）", "mono", "mono")

    # ---- 双目：相机管理 / 工作台 / 会话选择器 / 点选球心 ----
    with _mock16.patch.object(_cd16, "open_cameras") as _cam_st16:
        class _StereoCam16:
            _open_cameras = _gs16.StereoWindow._open_cameras
            task_owner = "stereo_test"

            def __init__(self):
                self.status = _status16
                self._refresh_state = lambda: None

        _StereoCam16()._open_cameras()
    ck("⑦ 双目「相机管理」真调用了对话框", _cam_st16.call_count == 1)
    _check_lifecycle16("⑧ 双目「相机管理」owner=task_owner、source=stereo",
                       "相机管理（双目）", "stereo_test", "stereo")

    with _mock16.patch.object(_gs16, "SessionPicker") as _picker16:
        class _StereoPickSession16:
            _pick_session = _gs16.StereoWindow._pick_session
            task_owner = "stereo_test"
            mode = "parallel"

            def __init__(self):
                self.var_session = SimpleNamespace(get=lambda: "")
                self._set_session = lambda *_a: None
                self._on_sessions_changed = lambda: None

        _StereoPickSession16()._pick_session()
    ck("⑨ 双目「会话选择器」真被调用", _picker16.call_count == 1)
    _check_lifecycle16("⑩ 双目「打开会话选择器」写 start+end",
                       "打开会话选择器（双目）", "stereo_test", "stereo")

    with _mock16.patch.object(_gs16, "pick_seeds", return_value=None):
        class _StereoSeed16:
            _start_seed = _gs16.StereoWindow._start_seed
            task_owner = "stereo_test"

            def __init__(self):
                self.var_session = SimpleNamespace(get=lambda: "sess")
                self.ball = SimpleNamespace(kind=lambda: "plastic")
                self.status = _status16

        _StereoSeed16()._start_seed()
    _check_lifecycle16("⑪ 双目「点选球心」写 start+end",
                       "点选球心（双目）", "stereo_test", "stereo")

    class _StereoBench16:
        _open_bench = _gs16.StereoWindow._open_bench
        task_owner = "stereo_test"

        def __init__(self):
            self.var_session = SimpleNamespace(get=lambda: "sess")
            self.app = SimpleNamespace(open_bench=_mock16.Mock())

    _StereoBench16()._open_bench()
    _check_lifecycle16("⑫ 双目「打开会话工作台」写 start+end",
                       "打开会话工作台", "stereo_test", "stereo")

    # ---- 数据管理：打开文件夹 / 分组落盘 / 回收站与清理回调 ----
    with _mock16.patch.object(_dm16, "open_in_explorer") as _expl16:
        class _DMExplorer16:
            _open_session_in_explorer = _dm16.DataManager._open_session_in_explorer
            root_dir = Path(_td16)

            def __init__(self):
                self._focused_item = lambda: SimpleNamespace(
                    path=Path(_td16), id="s1")
                self._log_line = lambda _text: None

        _DMExplorer16()._open_session_in_explorer()
    ck("⑬ 数据管理「打开会话文件夹」真调用了 explorer", _expl16.call_count == 1)
    _check_lifecycle16("⑭ 数据管理「打开会话文件夹」写 start+end",
                       "打开会话文件夹", "data_manager", "data_manager")

    class _DMGroup16:
        _after_collections_change = _dm16.DataManager._after_collections_change

        def __init__(self):
            self._persist_collections = lambda _what: True
            self._reload_groups = lambda: None
            self._refresh_group_tree = lambda: None
            self._apply_filters = lambda: None

    _DMGroup16()._after_collections_change("测试新建目录")
    _check_lifecycle16("⑮ 数据管理「分组变更」写 start+end",
                       "分组变更：测试新建目录", "data_manager", "data_manager")

    _trash_cb16: dict = {}

    class _FakeTrash16:
        def __init__(self, parent, root, on_done=None):
            _trash_cb16["on_done"] = on_done

    with _mock16.patch.object(_cleanup16, "TrashDialog", _FakeTrash16):
        class _DMTrash16:
            _open_trash = _dm16.DataManager._open_trash
            root_dir = Path(_td16)

            def __init__(self):
                self._top = SimpleNamespace()
                self.refresh = lambda: None

            def winfo_toplevel(self):
                return self._top

        _DMTrash16()._open_trash()
    _check_lifecycle16("⑯ 数据管理「打开回收站」写 start+end",
                       "打开回收站", "data_manager", "data_manager")
    ck("⑰ 回收站 on_done 回调已接上（恢复/彻底删除会留痕）",
       callable(_trash_cb16.get("on_done")))
    _trash_cb16["on_done"]()
    _check_lifecycle16("⑱ 数据管理「回收站操作完成」写 start+end",
                       "回收站操作完成", "data_manager", "data_manager")

    _cleanup_cb16: dict = {}

    class _FakeCleanup16:
        def __init__(self, parent, root, targets, on_done=None):
            _cleanup_cb16["on_done"] = on_done

    with _mock16.patch.object(_cleanup16, "CleanupDialog", _FakeCleanup16):
        class _DMCleanup16:
            _clean_selected = _dm16.DataManager._clean_selected
            root_dir = Path(_td16)

            def __init__(self):
                self.items = [SimpleNamespace(key="s1", path=Path(_td16))]
                self.selected = {"s1"}
                self._top = SimpleNamespace()
                self.refresh = lambda: None

            def _focused_item(self):
                return None

            def winfo_toplevel(self):
                return self._top

        _DMCleanup16()._clean_selected()
    ck("⑲ 清理 on_done 回调已接上（批量移到回收站会留痕）",
       callable(_cleanup_cb16.get("on_done")))
    _cleanup_cb16["on_done"]()
    _check_lifecycle16("⑳ 数据管理「清理完成」写 start+end",
                       "清理完成（移到回收站）", "data_manager", "data_manager")

    # ---- 真跑 _start_capture：命令必须被 capture_board 的参数解析器接受 ----
    _captured16: list[tuple] = []

    class _MonoCapture16:
        _common_camera_args = _gm16.MonoWindow._common_camera_args
        _camera_arg = staticmethod(_gm16.MonoWindow._camera_arg)
        _start_capture = _gm16.MonoWindow._start_capture
        _start = _gm16.MonoWindow._start

        def __init__(self):
            def _v(text: str):
                return SimpleNamespace(get=lambda: text)

            self.var_camera = _v("#0 stub cam")
            self.var_cols = _v("8")
            self.var_rows = _v("5")
            self.var_square = _v("25")
            self.var_target = _v("15")
            self.status = _status16
            self.app = SimpleNamespace(tasks=SimpleNamespace(
                start=lambda cmd, title, on_done=None, **kw: (
                    _captured16.append((cmd, title, kw)), SimpleNamespace())[1]))

    with _mock16.patch.object(_gm16._actions, "new_mono_session",
                              return_value=Path(_td16)), \
            _mock16.patch.object(_stale16, "staleness_note", return_value=""):
        _MonoCapture16()._start_capture()
    ck("㉑ 单目「拍标定图」只起一条命令，且带 owner=mono",
       len(_captured16) == 1 and _captured16[0][1] == "拍单目标定图"
       and _captured16[0][2].get("owner") == "mono")

    _cmd16 = _captured16[0][0] if _captured16 else []
    _ap16 = _cb16._build_parser()
    try:
        _args16 = _ap16.parse_args(_cmd16[2:])     # [0]=python, [1]=script
        _cb16._check_args(_ap16, _args16)
    except SystemExit as exc:                    # argparse 的 exit 2
        ck("㉒ _start_capture 的命令被 capture_board 接受（零参数错误）",
           False, f"argparse exit={exc.code}: {' '.join(_cmd16)}")
    else:
        ck("㉒ _start_capture 的命令被 capture_board 接受（零参数错误）",
           _args16.out == str(_td16) and _args16.camera == "0"
           and _args16.target == 15)

    # ---- E2E：这些真跑出来的 action 全部进 ConsoleWindow 的「全部任务」表 ----
    _console16 = _Console15([])
    _console16.refresh()
    _rows16 = {iid for iid, _v in _console16.tree.rows}
    _runs16 = {iid for iid, _v in _console16.run_tree.rows}
    _keys16 = [a["key"] for _lbl, a, _b, _o, _s in _ok16 if a is not None]
    _missing16 = [k for k in _keys16 if f"ext-{k}" not in _rows16]
    ck("㉓ 真跑出来的动作全部出现在「全部任务」表（E2E）",
       len(_keys16) == len(_ok16) and not _missing16,
       f"共 {len(_keys16)} 条，缺={_missing16}")
    ck("㉔ 这些动作都已结束，不在「正在运行」表里",
       not [k for k in _keys16 if k in _runs16])
    shutil.rmtree(_td16, ignore_errors=True)

    # ------------------------------------------------------------------ #
    # 17. F-D07：「正在运行」run_tree 选中 / 互斥 / 外部 PID 强杀回退
    # ------------------------------------------------------------------ #
    print("----- 17. 控制台 run_tree 选中 / 互斥 / 外部 PID 回退 -----")

    class _Btn17:
        def __init__(self):
            self._states: tuple[str, ...] = ()

        def state(self, spec=None):
            if spec is not None:
                self._states = tuple(spec)
            return self._states

    class _Tasks17:
        def __init__(self, tasks, ext_running):
            self._tasks = list(tasks)
            self._ext_running = list(ext_running)
            self.selected: list[int] = []
            self.killed: list[int] = []
            self.stopped: list[int] = []

        def tasks(self):
            return self._tasks

        def running(self):
            return [t for t in self._tasks if t.running]

        def external_running(self):
            return list(self._ext_running)

        def external_history(self):
            return []

        def select(self, tid):
            self.selected.append(tid)

        def kill_pid_tree(self, pid):
            self.killed.append(int(pid))
            return True

        def stop(self, task, graceful=True):
            self.stopped.append(task.tid)
            return True

    class _Console17:
        refresh = gc.ConsoleWindow.refresh
        _fill_running = gc.ConsoleWindow._fill_running
        _selected_tid = gc.ConsoleWindow._selected_tid
        _selected_ext_key = gc.ConsoleWindow._selected_ext_key
        _refresh_buttons = gc.ConsoleWindow._refresh_buttons
        _on_select = gc.ConsoleWindow._on_select
        _on_run_select = gc.ConsoleWindow._on_run_select
        _task_of_tid = gc.ConsoleWindow._task_of_tid
        _stop_selected = gc.ConsoleWindow._stop_selected

        def __init__(self, tasks, ext_running):
            self.app = SimpleNamespace(tasks=_Tasks17(tasks, ext_running))
            self.tree = _Tree15()
            self.run_tree = _Tree15()
            self._run_lf = _LF15()
            self._syncing_selection = False
            self.btn_stop_selected = _Btn17()
            self.btn_open_log = _Btn17()
            self.lines: list[str] = []

        def _append(self, text):
            self.lines.append(str(text))

    t17 = SimpleNamespace(
        tid=7, title="本地运行任务", proc=SimpleNamespace(pid=4444),
        log_path=Path(td10) / "t17.log", tail=deque(),
        running=True, exit_code=None, kill_note="",
        elapsed=lambda: 1.5,
    )
    ext_sub17 = {
        "key": "999999-1", "pid": 999999, "tid": 1, "title": "外部导出",
        "started": time.time(), "source": "data_manager",
    }
    ext_act17 = {
        "key": "888888-A1", "pid": 888888, "tid": "A1", "kind": "action",
        "cancelable": False, "title": "瞬时动作",
        "started": time.time(), "source": "mono",
    }
    con17 = _Console17([t17], [ext_sub17, ext_act17])
    con17.refresh()

    # 17a: run_tree 选中本地任务 -> _selected_tid 返回 7, _selected_ext_key 为 None, 互斥清 tree
    con17.tree.selection_set("7")
    con17.run_tree.selection_set("7")
    con17._on_run_select()
    ck("① run_tree 选中本地任务：_selected_tid=7 且清空 tree 选中",
       con17._selected_tid() == 7 and con17._selected_ext_key() is None
       and con17.tree.selection() == ()
       and "!disabled" in con17.btn_stop_selected.state()
       and "!disabled" in con17.btn_open_log.state())

    # 17b: tree 选中清空 run_tree，并刷新按钮状态
    con17.tree.selection_set("ext-999999-1")
    con17._on_select()
    ck("② tree 选中外部任务：清空 run_tree 且 _selected_ext_key='999999-1'",
       con17.run_tree.selection() == ()
       and con17._selected_tid() is None
       and con17._selected_ext_key() == "999999-1"
       and "!disabled" in con17.btn_stop_selected.state()
       and "disabled" in con17.btn_open_log.state())

    # 17c: run_tree 选中外部非 cancelable 子进程 -> _stop_selected 回退 kill_pid_tree(999999)
    con17.run_tree.selection_set("999999-1")
    con17._on_run_select()
    con17.refresh()
    ck("③ refresh() 保持 run_tree 选中状态不丢失",
       con17.run_tree.selection() == ("999999-1",)
       and con17.tree.selection() == ())
    con17._stop_selected()
    ck("④ run_tree 外部非可取消进程：_stop_selected 回退 kill_pid_tree(999999)",
       con17.app.tasks.killed == [999999]
       and any("PID 999999" in s for s in con17.lines))

    # 17d: run_tree 选中 kind='action' 非可取消动作 -> 不杀 PID、提示不可中断
    con17.lines.clear()
    con17.run_tree.selection_set("888888-A1")
    con17._on_run_select()
    con17._stop_selected()
    ck("⑤ run_tree 不可中断 action 不走 kill_pid_tree，仍报「不可中断」",
       con17.app.tasks.killed == [999999]
       and any("不可中断" in s for s in con17.lines))

    # ------------------------------------------------------------------ #
    # 18. Wave 9：注册表增量缓存 / 原子压缩 / 进度更新 / 清理历史
    # ------------------------------------------------------------------ #
    print("----- 18. 注册表缓存、压缩与清理历史（Wave 9）-----")
    import os as _os18

    _td18 = tempfile.mkdtemp(prefix="task_registry_w9_")
    _saved18 = reg.REGISTRY_PATH
    reg.REGISTRY_PATH = Path(_td18) / "_registry.jsonl"
    try:
        # 18a 缓存命中 + 增量追加复用同一个索引对象
        _k_a18 = f"{_os18.getpid()}-2001"
        reg.register_start(_fake_task(_os18.getpid(), 2001, "缓存A"),
                           source="test")
        _ = reg.external_running()
        _key18 = reg._registry_path_key()
        _idx_before = reg._INDEX_CACHE.get(_key18)
        _appended18 = f"{_os18.getpid()}-2002"
        with reg.REGISTRY_PATH.open("a", encoding="utf-8") as fh:
            fh.write(_json.dumps({
                "key": _appended18, "op": "start", "pid": _os18.getpid(),
                "tid": 2002, "title": "增量追加", "owner": "",
                "started": _time.time(), "ended": None, "exit_code": None,
                "stop_reason": None, "source": "test",
            }, ensure_ascii=False) + "\n")
        _keys_inc = {r.get("key") for r in reg.external_running()}
        _idx_after = reg._INDEX_CACHE.get(_key18)
        ck("① 增量追加复用同一缓存索引对象（只解析新增行、不整份重读）",
           _idx_before is not None and _idx_after is _idx_before
           and _keys_inc == {_k_a18, _appended18}
           and _idx_after.scan_pos == reg.REGISTRY_PATH.stat().st_size)
        _idx_hit = reg._INDEX_CACHE.get(_key18)
        _ = reg.external_history(limit=500)
        ck("② 文件未变时读取命中缓存（同一索引对象、不重读文件）",
           reg._INDEX_CACHE.get(_key18) is _idx_hit)

        # monkeypatch 到另一个路径 → 自动换索引；切回原路径仍可读
        _other18 = Path(_td18) / "other.jsonl"
        reg.REGISTRY_PATH = _other18
        _row_other18 = {
            "key": f"{_os18.getpid()}-2099", "op": "start",
            "pid": _os18.getpid(), "tid": 2099, "title": "另一账本",
            "owner": "", "started": _time.time(), "ended": None,
            "exit_code": None, "stop_reason": None, "source": "test",
        }
        _other18.write_text(_json.dumps(_row_other18, ensure_ascii=False) + "\n",
                            encoding="utf-8")
        _keys_other18 = {r.get("key") for r in reg.external_running()}
        ck("③ monkeypatch REGISTRY_PATH 后缓存自动失效并读新路径",
           _keys_other18 == {_row_other18["key"]})
        reg.REGISTRY_PATH = Path(_td18) / "_registry.jsonl"
        _keys_back18 = {r.get("key") for r in reg.external_running()}
        ck("④ 切回原路径仍读到原账本记录（缓存按路径分桶）",
           {_k_a18, _appended18} <= _keys_back18)

        # 整份重写（截断变小）→ 旧缓存必须失效
        _replaced18 = f"{_os18.getpid()}-2010"
        reg.REGISTRY_PATH.write_text(_json.dumps({
            "key": _replaced18, "op": "start", "pid": _os18.getpid(),
            "tid": 2010, "title": "替换后的账本", "owner": "",
            "started": _time.time(), "ended": None, "exit_code": None,
            "stop_reason": None, "source": "test",
        }, ensure_ascii=False) + "\n", encoding="utf-8")
        _keys_replaced18 = {r.get("key") for r in reg.external_running()}
        ck("⑤ 账本被截断/替换后缓存失效（旧 key 不残留、新 key 可见）",
           _keys_replaced18 == {_replaced18})

        # 18b update_action_status 进度快照并入运行记录
        h_prog18 = reg.register_action_start("进度行动", owner="test",
                                             source="test")
        _ok_ps18 = reg.update_action_status(
            h_prog18, status="进行中", stage="标定", progress=45)
        _rec_run18 = {r.get("key"): r for r in reg.external_running()}.get(
            h_prog18["key"], {})
        ck("⑥ update_action_status 的 stage/progress/status 被运行记录看到",
           _ok_ps18 and _rec_run18.get("op") == "start"
           and _rec_run18.get("stage") == "标定"
           and _rec_run18.get("progress") == 45.0
           and _rec_run18.get("status") == "进行中")
        reg.update_action_status(h_prog18, progress=80)
        _rec_run18b = {r.get("key"): r for r in reg.external_running()}.get(
            h_prog18["key"], {})
        reg.register_action_end(h_prog18, exit_code=0, status="完成")
        _after_end18 = reg.update_action_status(h_prog18, progress=99)
        _hist_prog18 = {r.get("key"): r
                        for r in reg.external_history(limit=500)}
        ck("⑦ 后续进度补丁保留旧字段；已结束任务不再接收进度更新",
           _rec_run18b.get("stage") == "标定"
           and _rec_run18b.get("progress") == 80.0
           and _after_end18 is False
           and _hist_prog18.get(h_prog18["key"], {}).get("op") == "end")

        # 18c 压缩：>1000 行（含坏行）保留存活运行记录 + 最近 max_history
        _comp_path18 = Path(_td18) / "compact.jsonl"
        reg.REGISTRY_PATH = _comp_path18
        _active_key18 = f"{_os18.getpid()}-3000"
        _base18 = 1_700_000_000.0
        _lines18 = [_json.dumps({
            "key": _active_key18, "op": "start", "pid": _os18.getpid(),
            "tid": 3000, "title": "仍在运行", "owner": "",
            "started": _time.time(), "ended": None, "exit_code": None,
            "stop_reason": None, "source": "test",
        }, ensure_ascii=False), "{这不是合法 JSON"]
        for _i18 in range(700):
            _ts18 = _base18 + 1000.0 + _i18 * 0.001
            _lines18.append(_json.dumps({
                "key": f"999000-{_i18}", "op": "start", "pid": 999000,
                "tid": _i18, "title": f"历史{_i18}", "owner": "",
                "started": _ts18, "ended": None, "exit_code": None,
                "stop_reason": None, "source": "test",
            }, ensure_ascii=False))
            _lines18.append(_json.dumps({
                "key": f"999000-{_i18}", "op": "end", "pid": 999000,
                "tid": _i18, "title": f"历史{_i18}", "owner": "",
                "started": _ts18, "ended": _ts18 + 2.0, "exit_code": 0,
                "stop_reason": None, "source": "test",
            }, ensure_ascii=False))
        _comp_path18.write_text("\n".join(_lines18) + "\n", encoding="utf-8")
        _before_bytes18 = _comp_path18.read_bytes()
        _not_compacted18 = reg.compact_registry(
            max_history=50, min_bytes=len(_before_bytes18) + 1)
        ck("⑧ 小于 min_bytes 时 compact_registry 返回 False 且不重写",
           _not_compacted18 is False
           and _comp_path18.read_bytes() == _before_bytes18)
        _shrunk18 = reg.compact_registry(max_history=50, min_bytes=0)
        _after_rows18 = [_json.loads(line) for line in
                         _comp_path18.read_text(encoding="utf-8").splitlines()
                         if line.strip()]
        _active_kept18 = [r for r in _after_rows18
                          if r.get("key") == _active_key18]
        _fins_kept18 = [r for r in _after_rows18
                        if r.get("key") != _active_key18]
        _started_vals18 = [float(r.get("started") or 0.0)
                           for r in _after_rows18]
        ck("⑨ compact_registry 缩小 >1000 行账本：留存活运行 + 最近 50 条历史",
           _shrunk18 is True
           and len(_before_bytes18) > len(_comp_path18.read_bytes())
           and len(_active_kept18) == 1
           and _active_kept18[0].get("op") == "start"
           and len(_fins_kept18) == 50
           and _started_vals18 == sorted(_started_vals18))
        ck("⑩ 压缩保留最近 50 条（最老键被丢弃、坏行消失、按 started 升序）",
           {r.get("key") for r in _fins_kept18}
           == {f"999000-{_i18}" for _i18 in range(650, 700)}
           and all(r.get("op") == "end" for r in _fins_kept18))
        _hist_comp18 = {r.get("key")
                        for r in reg.external_history(limit=500)}
        ck("⑪ 压缩后缓存失效：external_history 只看到保留的记录",
           _active_key18 in _hist_comp18
           and all(f"999000-{_i18}" in _hist_comp18 for _i18 in range(650, 700))
           and "999000-0" not in _hist_comp18)

        # 18d 自动压缩：账本 >512KiB 时 register_end 触发；小账本不动
        _auto_path18 = Path(_td18) / "auto.jsonl"
        reg.REGISTRY_PATH = _auto_path18
        _auto_lines18 = []
        for _i18 in range(3200):
            _ts18 = _base18 + _i18 * 0.01
            _auto_lines18.append(_json.dumps({
                "key": f"888000-{_i18}", "op": "start", "pid": 888000,
                "tid": _i18, "title": "自动压缩历史", "owner": "",
                "started": _ts18, "ended": None, "exit_code": None,
                "stop_reason": None, "source": "test",
            }, ensure_ascii=False))
            _auto_lines18.append(_json.dumps({
                "key": f"888000-{_i18}", "op": "end", "pid": 888000,
                "tid": _i18, "title": "自动压缩历史", "owner": "",
                "started": _ts18, "ended": _ts18 + 3.0, "exit_code": 0,
                "stop_reason": None, "source": "test",
            }, ensure_ascii=False))
        _auto_path18.write_text("\n".join(_auto_lines18) + "\n",
                                encoding="utf-8")
        _size_before18 = _auto_path18.stat().st_size
        _auto_task18 = _fake_task(_os18.getpid(), 3201, "触发自动压缩")
        reg.register_start(_auto_task18, source="test")
        reg.register_end(_auto_task18, source="test")
        _size_after18 = _auto_path18.stat().st_size
        ck("⑫ 账本 >512KiB 时 register_end 自动压缩（缩小生效）",
           _size_before18 > 512 * 1024 and _size_after18 < _size_before18)

        # 18e clear_finished_history：只留存活运行记录
        _clear_path18 = Path(_td18) / "clear.jsonl"
        reg.REGISTRY_PATH = _clear_path18
        h_alive18 = reg.register_action_start("仍在跑", owner="test",
                                              source="test")
        h_done18 = reg.register_action_start("已结束", owner="test",
                                             source="test")
        reg.register_action_end(h_done18, exit_code=0, status="完成")
        reg.register_start(_fake_task(999999, 4001, "死进程"), source="test")
        _pruned18 = reg.clear_finished_history()
        _hist_clear18 = reg.external_history(limit=500)
        _running_clear18 = reg.external_running()
        _lines_clear18 = [line for line in _clear_path18.read_text(
            encoding="utf-8").splitlines() if line.strip()]
        ck("⑬ clear_finished_history 清掉已结束/死记录并返回清理条数",
           _pruned18 == 2 and len(_lines_clear18) == 1
           and [r.get("key") for r in _running_clear18] == [h_alive18["key"]]
           and {r.get("key") for r in _hist_clear18} == {h_alive18["key"]})
        reg.register_action_end(h_alive18, exit_code=0)
    finally:
        reg.REGISTRY_PATH = _saved18
        shutil.rmtree(_td18, ignore_errors=True)

    # ------------------------------------------------------------------ #
    # 19. 控制台：已结束外部任务耗时格式化 / 实时阶段与进度
    # ------------------------------------------------------------------ #
    print("----- 19. 控制台：已结束耗时格式化与实时 stage/progress -----")

    class _Tree19:
        def __init__(self):
            self.rows: list[tuple[str, tuple]] = []

        def get_children(self):
            return []

        def delete(self, *a):
            pass

        def insert(self, parent, index, iid=None, values=()):
            self.rows.append((str(iid), tuple(values)))

        def exists(self, iid):
            return any(k == str(iid) for k, _ in self.rows)

        def selection(self):
            return ()

        def selection_set(self, *a):
            pass

    class _Tasks19:
        def __init__(self, tasks=None, history=None, running=None,
                     ext_running=None):
            self._tasks = list(tasks or [])
            self._hist = list(history or [])
            self._running = list(running or [])
            self._ext = list(ext_running or [])

        def tasks(self):
            return self._tasks

        def running(self):
            return self._running

        def external_history(self):
            return list(self._hist)

        def external_running(self):
            return list(self._ext)

    def _render19(tasks=None, history=None, running=None, ext_running=None):
        tree19 = _Tree19()
        run_tree19 = _Tree19()
        app19 = SimpleNamespace(tasks=_Tasks19(tasks, history, running,
                                               ext_running))
        win19 = SimpleNamespace(tree=tree19, run_tree=run_tree19, app=app19,
                                _selected_tid=lambda: None,
                                _selected_ext_key=lambda: None)
        win19._fill_running = (
            lambda local, external: gc.ConsoleWindow._fill_running(
                win19, local, external))
        gc.ConsoleWindow.refresh(win19)
        return tree19, run_tree19

    _old_gc_time19 = gc.time
    gc.time = SimpleNamespace(time=lambda: 10_000.0,
                              monotonic=_old_gc_time19.monotonic)
    try:
        _rec_ended19 = {
            "key": "ext-end", "op": "end", "pid": 123, "tid": 1,
            "title": "已结束外部", "started": 1000.0, "ended": 1012.5,
            "exit_code": 0, "stop_reason": None, "source": "data_manager",
        }
        _tree_e19, _ = _render19(history=[_rec_ended19])
        _shown_e19 = _tree_e19.rows[0][1][3] if _tree_e19.rows else None
        ck("① 已结束外部任务耗时 = ended - started（12.5s），不走秒",
           _shown_e19 == "12.5s", f"实际={_shown_e19!r}")
        _rec_ghost19 = {
            "key": "ext-ghost", "op": "end", "pid": 124, "tid": 2,
            "title": "崩溃外部", "started": 1000.0, "ended": None,
            "exit_code": None, "stop_reason": "exited_unrecorded",
            "source": "data_manager",
        }
        _tree_g19, _ = _render19(history=[_rec_ghost19])
        _shown_g19 = _tree_g19.rows[0][1][3] if _tree_g19.rows else None
        ck("② exited_unrecorded（ended=None）显示「—」而不是秒数",
           _shown_g19 == "—", f"实际={_shown_g19!r}")
        _rec_bad19 = dict(_rec_ended19, key="ext-bad", ended=900.0)
        _tree_b19, _ = _render19(history=[_rec_bad19])
        ck("③ ended < started 的异常 end 记录也显示「—」（不走秒）",
           _tree_b19.rows and _tree_b19.rows[0][1][3] == "—")
        _rec_run19 = {
            "key": "ext-run", "op": "start", "pid": 125, "tid": 3,
            "title": "运行中外部", "started": 9000.0, "stage": "标定",
            "progress": 45.0, "status": "进行中", "kind": "action",
            "source": "test",
        }
        _tree_r19, _run_r19 = _render19(history=[_rec_run19],
                                        ext_running=[_rec_run19])
        ck("④ 运行中外部记录按当前时间算耗时并带 stage/progress",
           _tree_r19.rows and _tree_r19.rows[0][1][3] == "1000.0s"
           and "标定" in _tree_r19.rows[0][1][4]
           and "45%" in _tree_r19.rows[0][1][4]
           and _run_r19.rows and "45%" in _run_r19.rows[0][1][4])

        class _Proc19:
            pid = 4322

        _task_run19 = SimpleNamespace(
            tid=9, title="本地运行", proc=_Proc19(), log_path=None, tail=[],
            running=True, exit_code=None, kill_note="", owner="",
            stage="录制", progress=60.0, elapsed=lambda: 3.0)
        _tree_l19, _run_l19 = _render19(tasks=[_task_run19],
                                        running=[_task_run19])
        ck("⑤ 本地运行任务状态列带 stage/progress（两张表都有）",
           "运行中" in _tree_l19.rows[0][1][4]
           and "录制" in _tree_l19.rows[0][1][4]
           and "60%" in _tree_l19.rows[0][1][4]
           and "60%" in _run_l19.rows[0][1][4])
    finally:
        gc.time = _old_gc_time19

    # ------------------------------------------------------------------ #
    # 20. TaskRunner：持久日志句柄 / 阶段进度 / 突发保护 / 重试与清理
    # ------------------------------------------------------------------ #
    print("----- 20. TaskRunner：持久句柄 / 进度 / 突发保护 / 重试清理 -----")
    import io as _io20

    with tempfile.TemporaryDirectory(prefix="task_runner_w9_",
                                     ignore_cleanup_errors=True) as _td20:
        _lines20: list[str] = []
        _changes20: list[int] = []
        _runner20 = tr.TaskRunner(
            root=None, on_log=_lines20.append,
            on_change=lambda: _changes20.append(1), log_dir=Path(_td20))
        _code20 = (
            "import time\n"
            "print('[进度] 120/400 (30%)', flush=True)\n"
            "print('[标定] 第1步', flush=True)\n"
            "print('[相机 左相机超长名字1234567890]', flush=True)\n"
            "time.sleep(0.4)\n"
            "print('plain-tail', flush=True)\n"
            "print('45%', flush=True)\n"
        )
        _t20 = _runner20.start([py, "-c", _code20], "自测-进度",
                               owner="mono")
        _fh20 = None
        _fh_seen20 = False
        _deadline20 = time.monotonic() + 15
        while time.monotonic() < _deadline20:
            _runner20.pump_once()
            if len(_t20.log_lines) >= 3 and _fh20 is None:
                _fh20 = _t20._log_fh
                _fh_seen20 = (_fh20 is not None and not _fh20.closed)
            if _t20.ended is not None and _t20._log_fh is None:
                break
            time.sleep(0.03)
        _runner20.pump_once()
        _log_text20 = (_t20.log_path.read_text(encoding="utf-8")
                       if _t20.log_path is not None and _t20.log_path.exists()
                       else "")
        ck("① 运行中持有同一个打开的日志句柄，结束后 finally 关闭",
           _fh_seen20 and _t20._log_fh is None
           and _fh20 is not None and _fh20.closed
           and "plain-tail" in _log_text20)
        ck("② 实时解析 stage / progress（方括号阶段 + 百分比/分式）",
           _t20.progress == 45.0
           and _t20.stage.startswith("相机") and len(_t20.stage) <= 24
           and _t20.last_line == "45%"
           and "plain-tail" in _t20.log_lines
           and tr._extract_progress("[进度] 120/400 (30%)") == 30.0
           and tr._extract_progress("45%") == 45.0
           and tr._extract_progress("2026/12/15") is None
           and tr._extract_stage("[标定] x") == "标定"
           and tr._extract_stage("[进度] 1/2") == "")
        _sig20 = _runner20._task_state_signature()
        _row20 = next((r for r in _sig20 if r[0] == _t20.tid), ())
        _t20.stage = "标定"
        _sig20b = _runner20._task_state_signature()
        _row20b = next((r for r in _sig20b if r[0] == _t20.tid), ())
        ck("③ 状态签名包含 stage 与整数 progress（推进时签名变化）",
           bool(_row20) and _row20[-2].startswith("相机")
           and _row20[-1] == int(_t20.progress)
           and _row20b[-2] == "标定" and _row20b != _row20)

        # restart：沿用原 cmd/title/owner/on_done，新 tid 新日志
        _done20: list = []

        def _pump20(task, seconds: float = 20.0, want: int = 0) -> None:
            _end = time.monotonic() + seconds
            while (task.running or len(_done20) < want) \
                    and time.monotonic() < _end:
                _runner20.pump_once()
                time.sleep(0.03)
            _runner20.pump_once()

        _t_rs20 = _runner20.start([py, "-c", "print('rs-ok')"], "自测-重试",
                                  on_done=_done20.append, owner="ow")
        _pump20(_t_rs20, want=1)
        _t_rs_new20 = _runner20.restart(_t_rs20)
        _pump20(_t_rs_new20, want=2)
        ck("④ restart 用原 cmd/title/owner/on_done 重起新任务并再次回调",
           _t_rs_new20 is not _t_rs20 and _t_rs_new20.tid != _t_rs20.tid
           and _t_rs_new20.cmd == _t_rs20.cmd
           and _t_rs_new20.title == _t_rs20.title
           and _t_rs_new20.owner == "ow"
           and _t_rs_new20.on_done is _t_rs20.on_done
           and _done20 == [_t_rs20, _t_rs_new20]
           and _t_rs_new20.ok)

        # clear_finished：只移出内存任务表，不删磁盘日志
        _paths20 = [t.log_path for t in _runner20.tasks()
                    if t.log_path is not None]
        _changes_before20 = len(_changes20)
        _removed20 = _runner20.clear_finished()
        _exists20 = all(p.exists() for p in _paths20)
        _removed_again20 = _runner20.clear_finished()
        ck("⑤ clear_finished 移除已结束本地任务、触发 on_change、保留磁盘日志",
           _removed20 == 3 and _runner20.tasks() == [] and _exists20
           and len(_changes20) > _changes_before20
           and _removed_again20 == 0)

        # 突发保护：1200 行输出单 tick 有上限，但最终一行不丢
        _burst_lines20: list[str] = []
        _burst_done20: list = []
        _burst_runner20 = tr.TaskRunner(
            root=None, on_log=_burst_lines20.append, log_dir=Path(_td20))
        _code_burst20 = ("for i in range(1200):\n"
                         "    print(f'line-{i}')\n"
                         "print('FINAL-LINE')\n")
        _t_burst20 = _burst_runner20.start([py, "-c", _code_burst20],
                                           "自测-突发",
                                           on_done=_burst_done20.append)
        _deadline_burst20 = time.monotonic() + 20
        while ((_t_burst20.ended is None
                or _burst_runner20._done_queue.empty())
               and time.monotonic() < _deadline_burst20):
            time.sleep(0.02)
        _before_burst20 = len(_burst_lines20)
        _burst_runner20.pump_once()
        _first_batch20 = len(_burst_lines20) - _before_burst20
        _guard20 = 0
        while (not _burst_runner20._log_queue.empty()
               or not _burst_runner20._done_queue.empty()) and _guard20 < 100:
            _burst_runner20.pump_once()
            _guard20 += 1
        _burst_prefix20 = f"[{_t_burst20.tid}] line-"
        _line_nums20 = [one for s in _burst_lines20
                        for one in str(s).splitlines()
                        if one.startswith(_burst_prefix20)]
        ck("⑥ 突发保护：单次 pump_once 限流，但所有行与最终行都不丢",
           0 < _first_batch20 <= tr.MAX_LOG_LINES_PER_PUMP
           and any("FINAL-LINE" in s for s in _burst_lines20)
           and len(_line_nums20) == 1200
           and _burst_done20 == [_t_burst20],
           f"首批 {_first_batch20} 行，总 {len(_burst_lines20)} 行")

    # ------------------------------------------------------------------ #
    # 21. 控制台日志：行数裁剪 / 关键字过滤 / 仅看选中 / 清空（无 Tk 替身）
    # ------------------------------------------------------------------ #
    print("----- 21. 控制台日志裁剪 / 过滤 / 仅看选中 / 清空 -----")

    class _FakeText21:
        def __init__(self):
            self.buf = ""
            self.state = "disabled"

        def configure(self, **kw):
            if "state" in kw:
                self.state = kw["state"]

        def insert(self, index, s):
            if self.state == "normal":
                self.buf += str(s)

        def delete(self, start, end):
            if str(start) == "1.0" and str(end) == "end":
                self.buf = ""
                return
            try:
                first_kept = int(str(end).split(".")[0]) - 1
            except (ValueError, IndexError):
                return
            parts = self.buf.splitlines(keepends=True)
            self.buf = "".join(parts[first_kept:]) if first_kept < len(parts) else ""

        def index(self, spec):
            if not self.buf:
                return "1.0"
            return f"{self.buf.count(chr(10))}.0"

        def yview(self):
            return (0.0, 1.0)

        def see(self, *a):
            pass

    class _Var21:
        def __init__(self, value):
            self._value = value

        def get(self):
            return self._value

        def set(self, value):
            self._value = value

    class _LogWin21:
        _append = gc.ConsoleWindow._append
        _line_matches_filter = gc.ConsoleWindow._line_matches_filter
        _apply_log_filter = gc.ConsoleWindow._apply_log_filter
        _clear_log = gc.ConsoleWindow._clear_log
        _trim_log_widget = gc.ConsoleWindow._trim_log_widget
        _insert_log_text = gc.ConsoleWindow._insert_log_text

        def __init__(self):
            self._all_log_lines = deque(maxlen=gc.MAX_LOG_WIDGET_LINES)
            self._log_filter_var = _Var21("")
            self._only_selected_var = _Var21(False)
            self.text = _FakeText21()
            self._sel_tid = 1

        def _selected_tid(self):
            return self._sel_tid

        def _selected_ext_key(self):
            return None

    _lw21 = _LogWin21()
    for _i21 in range(4105):
        _lw21._append(f"L{_i21}")
    _widget_lines21 = _lw21.text.buf.count("\n")
    ck("① 日志缓冲与控件均裁到 4000 行上限（保留最新、砍最旧）",
       gc.MAX_LOG_WIDGET_LINES == 4000
       and len(_lw21._all_log_lines) == 4000
       and _lw21._all_log_lines[0] == "L105"
       and _lw21._all_log_lines[-1] == "L4104"
       and 0 < _widget_lines21 <= 4000)
    _lw21._append("[1] alpha needle")
    _lw21._append("[2] beta needle")
    _lw21._append("[1] gamma other")
    _lw21._log_filter_var.set("NEEDLE")
    _lw21._apply_log_filter()
    ck("② 关键字过滤（大小写不敏感）只显示命中行",
       "alpha needle" in _lw21.text.buf
       and "beta needle" in _lw21.text.buf
       and "gamma other" not in _lw21.text.buf)
    _lw21._log_filter_var.set("")
    _lw21._only_selected_var.set(True)
    _lw21._sel_tid = 1
    _lw21._apply_log_filter()
    ck("③ 「仅看选中任务」只显示当前选中 tid 的日志行",
       "alpha needle" in _lw21.text.buf
       and "gamma other" in _lw21.text.buf
       and "beta needle" not in _lw21.text.buf)
    _lw21._sel_tid = 2
    _lw21._apply_log_filter()
    ck("④ 切换选中 tid → 过滤结果跟着换",
       "beta needle" in _lw21.text.buf
       and "alpha needle" not in _lw21.text.buf)
    _lw21._clear_log()
    ck("⑤ 清空日志：缓冲与控件都归零",
       len(_lw21._all_log_lines) == 0 and _lw21.text.buf == "")

    # ------------------------------------------------------------------ #
    # 22. 控制台按钮：重试选中 / 清理已完成
    # ------------------------------------------------------------------ #
    print("----- 22. 控制台按钮状态：重试选中 / 清理已完成 -----")

    class _Tasks22:
        def __init__(self, tasks):
            self._tasks = list(tasks)
            self.restarted: list = []
            self.cleared = 0
            self.selected: list[int] = []

        def tasks(self):
            return list(self._tasks)

        def running(self):
            return [t for t in self._tasks if t.running]

        def external_running(self):
            return []

        def external_history(self):
            return []

        def select(self, tid):
            self.selected.append(tid)

        def restart(self, task):
            self.restarted.append(task)
            return SimpleNamespace(tid=99)

        def clear_finished(self):
            self.cleared += 1
            return 1

        def stop(self, task, graceful=True):
            return True

        def stop_all(self, graceful=True):
            return 0

    class _Console22:
        refresh = gc.ConsoleWindow.refresh
        _fill_running = gc.ConsoleWindow._fill_running
        _selected_tid = gc.ConsoleWindow._selected_tid
        _selected_ext_key = gc.ConsoleWindow._selected_ext_key
        _refresh_buttons = gc.ConsoleWindow._refresh_buttons
        _on_select = gc.ConsoleWindow._on_select
        _task_of_tid = gc.ConsoleWindow._task_of_tid
        _retry_selected = gc.ConsoleWindow._retry_selected
        _clear_finished = gc.ConsoleWindow._clear_finished

        def __init__(self, tasks):
            self.app = SimpleNamespace(tasks=_Tasks22(tasks))
            self.tree = _Tree15()
            self.run_tree = _Tree15()
            self._run_lf = _LF15()
            self._syncing_selection = False
            self.btn_stop_selected = _Btn17()
            self.btn_open_log = _Btn17()
            self.btn_retry_selected = _Btn17()
            self.btn_clear_finished = _Btn17()
            self.lines22: list[str] = []

        def _append(self, text):
            self.lines22.append(str(text))

    _t_fin22 = SimpleNamespace(
        tid=8, title="已完成任务", proc=SimpleNamespace(pid=4444),
        log_path=None, tail=[], running=False, exit_code=0, kill_note="",
        stage="", progress=None, elapsed=lambda: 2.0)
    _t_run22 = SimpleNamespace(
        tid=9, title="运行中任务", proc=SimpleNamespace(pid=4445),
        log_path=None, tail=[], running=True, exit_code=None, kill_note="",
        stage="标定", progress=20.0, elapsed=lambda: 1.0)
    _con22 = _Console22([_t_fin22, _t_run22])
    _con22.refresh()
    _con22.tree.selection_set("8")
    _con22._on_select()
    _retry_fin_ok = ("!disabled" in _con22.btn_retry_selected.state())
    _retry_run_disabled = None
    _con22.tree.selection_set("9")
    _con22._on_select()
    _retry_run_disabled = ("disabled" in _con22.btn_retry_selected.state())
    ck("① 选中已完成本地任务：重试按钮可用；运行中任务：重试禁用",
       _retry_fin_ok and _retry_run_disabled
       and "!disabled" in _con22.btn_clear_finished.state())
    _con22.tree.selection_set("8")
    _con22._on_select()
    _con22._retry_selected()
    ck("② 点「重试选中」调用 tasks.restart(task)",
       _con22.app.tasks.restarted == [_t_fin22]
       and any("99" in s for s in _con22.lines22))
    _orig_clear_hist22 = gc.clear_finished_history
    gc.clear_finished_history = lambda: 4
    try:
        _con22._clear_finished()
    finally:
        gc.clear_finished_history = _orig_clear_hist22
    ck("③ 点「清理已完成」清本地已完成任务 + 清账本历史",
       _con22.app.tasks.cleared == 1
       and any("4" in s for s in _con22.lines22))

    ok = all(v for _n, v in results)
    bad = [n for n, v in results if not v]
    # 还原全局账本路径，删掉本次测试的临时账本（不留任何 logs/ 下的痕迹）
    _reg_all.REGISTRY_PATH = _real_reg_all
    shutil.rmtree(_td_reg_all, ignore_errors=True)
    if bad:
        print(f"\n不达标 {len(bad)} 项：")
        for n in bad:
            print(f"  · {n}")
    print("\n判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
