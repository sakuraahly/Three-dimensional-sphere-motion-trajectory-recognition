"""Hardware-free daemon_v1 integration check for the Electron migration."""

import json
import base64
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from apps.bridge.daemon_v1 import RPC_METHODS
from apps.daemon.server import RPC_HANDLERS

assert set(RPC_METHODS) == set(RPC_HANDLERS), set(RPC_METHODS) ^ set(RPC_HANDLERS)
token = "track-c-integration"
proc = subprocess.Popen(
    [sys.executable, "-B", str(ROOT / "apps" / "daemon" / "server.py"), "--watch-stdin"],
    cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    text=True, env={**os.environ, "SM_DAEMON_TOKEN": token},
    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
)
try:
    ready = json.loads(proc.stdout.readline())
    assert ready["ok"] and ready["port"] > 0

    def rpc(method, params=None):
        data = json.dumps({"jsonrpc": "2.0", "id": method, "method": method,
                           "params": params or {}}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{ready['port']}/rpc", data,
            {"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.load(response)
        assert result["ok"], result
        return result["data"]

    def rpc_error(method, params):
        data = json.dumps({"jsonrpc": "2.0", "id": method, "method": method,
                           "params": params}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{ready['port']}/rpc", data,
            {"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=15) as response:
            result = json.load(response)
        assert result["ok"] is False and result["code"] in ("invalid_params", "bad_params", "not_found"), result
        return result

    state = rpc("system.state")
    assert set(("left", "right", "main")) <= set(state["camera_roles"])
    assert state["containers"] == ["auto", "mp4", "mkv", "avi"]
    assert rpc("help.topics")["total"] > 0
    assert "devices" in rpc("camera.list")
    assert "items" in rpc("task.list")
    # ---- S5-B: task.events stamp dedupe / changed-task diffing ----
    from apps._task_registry import REGISTRY_PATH
    events_first = rpc("task.events", {})
    assert isinstance(events_first["stamp"], str) and events_first["stamp"], events_first
    assert events_first["changed"] is True, events_first
    assert isinstance(events_first["tasks"], list) and "running_count" in events_first, events_first
    events_same = rpc("task.events", {"since_stamp": events_first["stamp"]})
    assert events_same["changed"] is False and events_same["tasks"] == [], events_same
    assert events_same["dropped"] == [] and events_same["stamp"] == events_first["stamp"], events_same
    registry_backup = REGISTRY_PATH.read_bytes() if REGISTRY_PATH.is_file() else None
    try:
        with REGISTRY_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "key": "s5b-verify-ledger-change", "op": "start", "pid": 1, "tid": 1,
                "title": "s5b verify", "owner": "verify", "started": time.time(),
                "ended": None, "exit_code": None, "stop_reason": None,
                "source": "verify",
            }, ensure_ascii=False) + "\n")
        events_changed = rpc("task.events", {"since_stamp": events_first["stamp"]})
        assert events_changed["changed"] is True, events_changed
        assert events_changed["stamp"] != events_first["stamp"], events_changed
        assert any(t["key"] == "s5b-verify-ledger-change"
                   for t in events_changed["tasks"]), events_changed
    finally:
        if registry_backup is None:
            REGISTRY_PATH.unlink(missing_ok=True)
        else:
            REGISTRY_PATH.write_bytes(registry_backup)
    assert set(RPC_METHODS) == set(RPC_HANDLERS), set(RPC_METHODS) ^ set(RPC_HANDLERS)
    assert len(RPC_METHODS) == 62

    # Action entries have no subprocess log file; task.log must expose their ledger trace.
    from apps import _task_registry
    action = _task_registry.register_action_start(
        "verify action audit", owner="verify", source="integration", meta={"purpose": "audit"})
    _task_registry.register_action_end(action, exit_code=0, status="完成")
    audit = rpc("task.log", {"key": action["key"]})
    assert audit["synthetic"] is True and audit["offset"] == 0, audit
    assert audit["next_offset"] > 0 and "任务键" in audit["text"], audit
    assert "verify action audit" in audit["text"] and "purpose" in audit["text"], audit
    audit_tail = rpc("task.log", {"key": action["key"], "offset": audit["next_offset"]})
    assert audit_tail["lines"] == [] and audit_tail["next_offset"] == audit["next_offset"]

    status = rpc("media.preview.status")
    assert status["active_preview_streams"] == 0 and status["held_camera_keys"] == [], status
    assert rpc("media.preview.stop_all") == {"released": 0, "active": 0}
    media_url = f"http://127.0.0.1:{ready['port']}/media/status"
    req = urllib.request.Request(media_url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=15) as response:
        assert json.load(response) == rpc("media.preview.status")
    try:
        urllib.request.urlopen(media_url, timeout=15)
        raise AssertionError("media status accepted missing bearer token")
    except urllib.error.HTTPError as exc:
        assert exc.code == 401
    import cv2
    import numpy as np
    with tempfile.TemporaryDirectory(prefix="daemon-snapshot-") as media_root:
        image_path = Path(media_root) / "frame.png"
        assert cv2.imwrite(str(image_path), np.zeros((12, 16, 3), dtype=np.uint8))
        snapshot = rpc("media.snapshot", {"source": str(image_path), "width": 8, "height": 6})
        jpeg = base64.b64decode(snapshot["jpeg_b64"], validate=True)
        decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert snapshot["ok"] and snapshot["codec"] == "jpeg" and jpeg[:2] == b"\xff\xd8"
        assert (snapshot["width"], snapshot["height"]) == (8, 6)
        assert decoded.shape[:2] == (6, 8)
    assert rpc("media.snapshot", {"source": "missing-image.png"})["error"] == "source_unavailable"

    # ---- S5-B: task.log 旧契约不变 + 增量尾部读取 ----
    log_root = ROOT / "logs" / "tasks" / "s5b-verify"
    log_file = log_root / "s5b-verify-log.log"
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        log_file.write_text("line one\nline two\n", encoding="utf-8")
        plain = rpc("task.log", {"key": "s5b-verify-log"})
        assert plain["lines"] == ["line one", "line two"], plain
        assert "offset" not in plain and "next_offset" not in plain, plain
        inc = rpc("task.log", {"key": "s5b-verify-log", "offset": 0, "max_bytes": 1024})
        assert inc["offset"] == 0 and inc["next_offset"] > 0, inc
        assert inc["truncated"] is False and inc["lines"] == ["line one", "line two"], inc
        tail = rpc("task.log", {"key": "s5b-verify-log", "offset": inc["next_offset"]})
        assert tail["lines"] == [] and tail["offset"] == inc["next_offset"], tail
    finally:
        log_file.unlink(missing_ok=True)
        try:
            log_root.rmdir()
        except OSError:
            pass

    assert "items" in rpc("mono.sessions.list")
    assert "items" in rpc("stereo.sessions.list")
    assert not rpc("stereo.validate", {"method": "chain", "root": "nonexistent-calibration"})["ok"]
    assert "ok" in rpc("stereo.validate", {"method": "device90", "force_save": True,
        "container": "mp4", "wide_angle": True, "fix_principal_point": True})
    rpc_error("stereo.validate", {"mode": "invalid"})
    rpc_error("stereo.validate", {"container": "mp3"})
    rpc_error("stereo.validate", {"width": -1})
    rpc_error("stereo.verify_calib", {"npz": "missing-calibration.npz"})
    rpc_error("mono.record.start", {"container": "mp3"})
    # camera.pin 的 schema 校验：角色必须是 left/right/main，拼错的角色要被拒。
    rpc_error("camera.pin", {"role": "invalid", "value": "id:no-such-device"})
    from calib.device90_session import Device90Frame, load_device90_draft, write_device90_draft
    with tempfile.TemporaryDirectory(prefix="d90-daemon-") as temp_root:
        created = rpc("device90.session.create", {"root": temp_root, "left_cam": "left",
            "right_cam": "right", "cols": 8, "rows": 5, "square": 25, "step_mm": 25})
        assert created["capture_schema"] == 2 and created["status"] == "待拍摄"
        assert created["active_segment"] == "A" and created["k"] == 0
        assert rpc("device90.session.status", {"root": temp_root}) == created
        rpc_error("device90.session.advance", {"root": temp_root, "delta_d_mm": 25})
        path = Path(temp_root) / "session.json"
        draft = load_device90_draft(path)
        draft.stages["A"].frames.append(Device90Frame(0, 0, "left/shot_0.png"))
        draft.awaiting_move = True
        write_device90_draft(path, draft)
        advanced = rpc("device90.session.advance", {"root": temp_root, "delta_d_mm": 25})
        assert advanced["k"] == 1 and advanced["delta_d_mm"] == 25
        assert advanced["status"] == "待拍摄"
        finished = rpc("device90.session.finish_segment", {"root": temp_root})
        assert finished["status"] == "本段已结束"
        switched = rpc("device90.session.switch_b", {"root": temp_root,
            "confirmed_reset_and_rotate": True})
        assert switched["active_segment"] == "B" and switched["k"] == 0
        assert switched["capture_schema"] == load_device90_draft(path).raw["device90"]["capture_schema"]
    # ---- Data Manager RPC lifecycle (S3-A) ----
    # RPC schema parity: GET /schema 与桥接注册表、daemon 处理器三方一致。
    schema = json.load(urllib.request.urlopen(
        f"http://127.0.0.1:{ready['port']}/schema", timeout=15))
    assert set(schema["methods"]) == set(RPC_METHODS)
    pin_schema = schema["methods"]["camera.pin"]
    assert "value" in pin_schema["params"], pin_schema
    assert pin_schema["params"]["role"]["enum"] == ["left", "right", "main"], pin_schema
    dts = (ROOT / "electron" / "src" / "daemon_types.d.ts").read_text(encoding="utf-8")
    rpc_types = dts.split("export interface DaemonRpcMethods {", 1)[1].split("\n}", 1)[0]
    typed_methods = set(re.findall(r"^  '([^']+)':", rpc_types, re.MULTILINE))
    assert typed_methods == set(RPC_METHODS) == set(RPC_HANDLERS) == set(schema["methods"]), (
        typed_methods ^ set(RPC_METHODS))

    # ---- FOV Manager & calibration sync lifecycle (S5-A) ----
    # 注册表三方一致（RPC_METHODS / RPC_HANDLERS / daemon_types.d.ts）。
    assert set(RPC_METHODS) == set(RPC_HANDLERS), set(RPC_METHODS) ^ set(RPC_HANDLERS)
    for name in ("fov.get", "fov.set", "fov.reset"):
        assert name in RPC_METHODS and name in RPC_HANDLERS, name
        assert f"'{name}'" in dts, name

    with tempfile.TemporaryDirectory(prefix="fov-daemon-") as fov_root:
        base = Path(fov_root)
        cfg = base / "config"
        cfg.mkdir(parents=True)
        store_path = cfg / "profiles.json"
        store_path.write_text(json.dumps({
            "schema": "sphere-rig-profiles", "version": 1,
            "active": "test-rig",
            "profiles": {"test-rig": {
                "name": "test-rig", "stereo_mode": "parallel",
                "fov": None, "fov_apply": False,
            }},
        }, ensure_ascii=False), encoding="utf-8")
        scope = {"root": str(base)}

        empty = rpc("fov.get", scope)
        assert empty["profile"] == "test-rig" and not empty["has_record"], empty
        assert empty["enabled"] is False and empty["fov"] is None, empty
        assert "calibration" in empty and "state" in empty["calibration"], empty

        valid_fov = {
            "reference_side": "left", "crop_side": "right",
            "crop_rect": [10, 20, 1600, 900], "target_size": [1684, 978],
            "scale": 0.667, "method": "sift", "inliers": 296, "quality": 0.51,
            "left_size": [2560, 1440], "right_size": [2560, 1440],
        }
        saved = rpc("fov.set", {**scope, "enabled": True, "fov": valid_fov,
                                "fov_deg": 60.0})
        assert saved["enabled"] is True and saved["has_record"] is True, saved
        assert saved["crop_rect"] == [10, 20, 1600, 900], saved
        assert saved["margin"] == {"left": 10, "top": 20, "right": 74, "bottom": 58}, saved
        assert saved["fov"]["scale"] == 0.667 and saved["fov"]["quality"] == 0.51, saved
        assert "manual:fov_deg=60" in saved["fov"]["source"], saved
        assert saved["backup"] and Path(saved["backup"]).is_file(), saved
        assert saved["calibration"]["state"], saved

        reread = rpc("fov.get", scope)
        assert reread["enabled"] is True and reread["has_record"] is True, reread
        assert reread["fov"]["scale"] == 0.667 and reread["status"] == "applied", reread

        # 无效值必须被 daemon 拒绝，且不能改坏原档。
        rpc_error("fov.set", {**scope, "enabled": "yes"})
        rpc_error("fov.set", {**scope, "fov": {**valid_fov, "scale": -1}})
        rpc_error("fov.set", {**scope, "fov": {**valid_fov, "crop_rect": [1, 2, 3]}})
        rpc_error("fov.set", {**scope, "fov": {**valid_fov, "quality": 2.0}})
        rpc_error("fov.set", {**scope, "profile": "missing-rig", "enabled": False})
        rpc_error("fov.set", {**scope, "enabled": True, "fov": None})
        assert rpc("fov.get", scope)["fov"]["scale"] == 0.667

        # 只改开关时记录保留；reset 则清记录并关开关，两者都留备份。
        toggled = rpc("fov.set", {**scope, "enabled": False})
        assert toggled["enabled"] is False and toggled["has_record"] is True, toggled
        reset = rpc("fov.reset", scope)
        assert reset["reset"] is True and not reset["has_record"], reset
        assert reset["enabled"] is False and reset["fov"] is None, reset
        assert reset["backup"] and Path(reset["backup"]).is_file(), reset
        assert rpc("fov.get", scope)["has_record"] is False

        doc = json.loads(store_path.read_text(encoding="utf-8"))
        doc["active"] = None
        store_path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        assert rpc("fov.get", scope)["status"] == "no_active_profile"

    # ---- S5.5-A: shared UI preferences (prefs.get / prefs.set) ----
    # 与 Tk 共用 config/gui_state.json；root 覆盖把写盘关进临时目录。
    assert set(RPC_METHODS) == set(RPC_HANDLERS), set(RPC_METHODS) ^ set(RPC_HANDLERS)
    for name in ("prefs.get", "prefs.set"):
        assert name in RPC_METHODS and name in RPC_HANDLERS, name
        assert f"'{name}'" in dts, name
    with tempfile.TemporaryDirectory(prefix="prefs-daemon-") as prefs_root:
        base = Path(prefs_root)
        (base / "config").mkdir(parents=True)
        store = base / "config" / "gui_state.json"
        # 先放一枚 Tk 自己的键，确认 prefs.set 不会把别的偏好冲掉。
        store.write_text(json.dumps({"mono.camera": "id:tk-camera"}, ensure_ascii=False),
                         encoding="utf-8")
        scope = {"root": str(base)}

        empty = rpc("prefs.get", scope)
        assert empty["values"] == {}, empty
        assert empty["store"] == str(store), empty

        valid = {
            "board.cols": 9, "board.rows": 6, "board.square_mm": 30,
            "mono.target": 16, "mono.wide_angle": True,
            "mono.fix_principal_point": "1", "mono.container": "mkv",
            "stereo.target": 21, "stereo.container": "mp4",
            "stereo.stationary_px": 4, "stereo.min_sharpness": 900,
            "stereo.relaxed": True, "stereo.expected_baseline_mm": 180.5,
            "stereo.axis": "y", "stereo.rot_angle_deg": 90,
            "stereo.wide_angle": False, "stereo.fix_principal_point": True,
        }
        saved = rpc("prefs.set", {**scope, "values": valid})
        assert saved["saved"] is True and saved["total"] == len(valid), saved
        assert saved["store"] == str(store), saved
        reread = rpc("prefs.get", scope)
        assert reread["values"] == saved["values"], reread
        assert reread["values"]["board.cols"] == 9, reread
        assert reread["values"]["board.square_mm"] == 30, reread
        assert reread["values"]["mono.wide_angle"] == "1", reread  # Tk get_str("0"/"1")
        assert reread["values"]["stereo.relaxed"] is True, reread   # Tk get_bool()
        mono_only = rpc("prefs.get", {**scope, "prefix": "mono."})
        assert set(mono_only["values"]) == {"mono.target", "mono.wide_angle",
            "mono.fix_principal_point", "mono.container"}, mono_only
        doc = json.loads(store.read_text(encoding="utf-8"))
        assert doc["mono.camera"] == "id:tk-camera", doc  # Tk 的键原样保留
        assert doc["mono.wide_angle"] == "1" and doc["stereo.relaxed"] is True, doc
        assert not list(base.glob("config/*.tmp")), "atomic write left temp files"

        # 未知前缀 / 派生量 / 不安全键 / 错类型一律 bad_params，且不改坏原档。
        rejected = rpc_error("prefs.set", {**scope, "values": {"evil.key": 1}})
        assert rejected["code"] == "bad_params", rejected
        rejected = rpc_error("prefs.set", {**scope, "values": {"mono.session_root": "../escape"}})
        assert rejected["code"] == "bad_params", rejected
        rejected = rpc_error("prefs.set", {**scope, "values": {"board.cols": {"x": 1}}})
        assert rejected["code"] == "bad_params", rejected
        rejected = rpc_error("prefs.set", {**scope, "values": {"stereo.baseline_mm": 100}})
        assert rejected["code"] == "bad_params", rejected
        rejected = rpc_error("prefs.get", {**scope, "prefix": "evil."})
        assert rejected["code"] == "bad_params", rejected
        assert rpc("prefs.get", scope)["values"] == saved["values"]

    with tempfile.TemporaryDirectory(prefix="dm-daemon-") as dm_root:
        base = Path(dm_root)
        sessions_root = base / "data" / "stereo"
        session_dir = sessions_root / "20260101-010101"
        (session_dir / "derived").mkdir(parents=True)
        (session_dir / "session.json").write_text(json.dumps({
            "schema": "sphere-stereo-session", "version": 1,
            "id": "20260101-010101", "created": "2026-01-01 01:01:01",
            "label": "before", "notes": "",
            "left": {"role": "left", "video": "left.mkv", "frame_count": 12,
                     "width": 640, "height": 480},
            "right": {"role": "right", "video": "right.mkv", "frame_count": 12,
                      "width": 640, "height": 480},
        }, ensure_ascii=False), encoding="utf-8")
        (session_dir / "derived" / "traj3d.json").write_text(json.dumps({
            "schema": "sphere-stereo-visualization",
            "samples": [{"frame": 0, "t": 0.0, "xyz": [0, 0, 1], "matched": True}],
            "trajectory": [],
        }, ensure_ascii=False), encoding="utf-8")

        rows = rpc("data.sessions.list", {"root": str(sessions_root)})["items"]
        assert len(rows) == 1 and rows[0]["rel_path"] == "20260101-010101", rows
        assert rows[0]["kind"] == "stereo" and rows[0]["has_traj3d"] and rows[0]["usable"]
        rel = rows[0]["rel_path"]

        detail = rpc("data.session.inspect", {"rel_path": rel, "root": str(sessions_root)})
        assert detail["label"] == "before" and detail["metadata"]["id"] == "20260101-010101"
        assert detail["trajectory"]["has_traj3d"] and any(
            s["name"] == "traj3d.json" for s in detail["sidecars"])

        renamed = rpc("data.session.rename", {"rel_path": rel, "root": str(sessions_root),
            "label": "after", "notes": "tagged"})
        assert renamed["label"] == "after" and renamed["notes"] == "tagged"
        assert rpc("data.session.inspect", {"rel_path": rel,
            "root": str(sessions_root)})["label"] == "after"
        assert any(p.name.startswith("session.json.bak-") for p in session_dir.iterdir())

        zip_out = base / "export.zip"
        exported = rpc("data.session.export", {"rel_path": rel,
            "root": str(sessions_root), "dest_zip": str(zip_out)})
        assert exported["mode"] == "zip" and zip_out.is_file() and zip_out.stat().st_size > 0

        trashed = rpc("data.session.trash", {"rel_path": rel, "root": str(sessions_root)})
        assert trashed["is_trashed"] and not session_dir.exists()
        assert rpc("data.sessions.list", {"root": str(sessions_root)})["total"] == 0
        with_trash = rpc("data.sessions.list", {"root": str(sessions_root),
            "include_trash": True})["items"]
        assert len(with_trash) == 1 and with_trash[0]["is_trashed"]
        assert rpc("data.session.inspect", {"rel_path": trashed["rel_path"],
            "root": str(sessions_root)})["is_trashed"]

        restored = rpc("data.session.restore", {"trash_rel_path": trashed["rel_path"],
            "root": str(sessions_root)})
        assert restored["restored"] == 1 and (session_dir / "session.json").is_file()
        assert rpc("data.sessions.list", {"root": str(sessions_root)})["total"] == 1

        repo_calib = ROOT / "config" / "calib"
        calib_dir = base / "config" / "calib"
        calib_dir.mkdir(parents=True)
        for name in ("平行装置.npz", "平行装置.json", "实验性质平行装置1.npz",
                     "实验性质平行装置1.json", "工业相机_左_mono.json",
                     "工业相机_右_mono.json"):
            shutil.copy2(repo_calib / name, calib_dir / name)
        (base / "config" / "stereo_calibration.npz").write_bytes(
            (repo_calib / "实验性质平行装置1.npz").read_bytes())
        (base / "config" / "stereo_calibration.json").write_bytes(
            (repo_calib / "实验性质平行装置1.json").read_bytes())
        (base / "config" / "mono_calibration.json").write_bytes(
            (repo_calib / "工业相机_右_mono.json").read_bytes())

        calibs = rpc("data.calibs.list", {"root": str(base)})["items"]
        assert len(calibs) >= 6
        assert any(i["kind"] == "mono" for i in calibs)
        assert any(i["kind"] == "stereo" for i in calibs)
        assert all("active" in i and "usable" in i and "warnings" in i for i in calibs)
        stereo_calib = next(i for i in calibs
                            if i["name"] == "平行装置" and i["kind"] == "stereo")
        activated = rpc("data.calib.activate", {"calib_path": stereo_calib["path"],
            "kind": "stereo", "root": str(base)})
        assert len(activated["backups"]) == 2 and len(activated["activated"]) == 2, activated
        assert (base / "config" / "stereo_calibration.npz").is_file()
        mono_calib = next(i for i in calibs if "左_mono" in i["name"])
        activated_mono = rpc("data.calib.activate", {"calib_path": mono_calib["path"],
            "kind": "mono", "root": str(base)})
        assert len(activated_mono["backups"]) == 1 and len(activated_mono["activated"]) == 1

        rpc_error("data.session.inspect", {"rel_path": "../../escape",
                                           "root": str(sessions_root)})
        rpc_error("data.session.export", {"rel_path": rel, "root": str(sessions_root)})
        rpc_error("data.calib.activate", {"calib_path": "config/calib/平行装置.npz",
            "kind": "invalid", "root": str(base)})

    bad = urllib.request.Request(f"http://127.0.0.1:{ready['port']}/rpc",
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "calib.mono.start",
                    "params": {}}).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(bad, timeout=15) as response:
        assert not json.load(response)["ok"]
    print(f"daemon unit/integration: 1 suite PASS; RPC methods={len(RPC_METHODS)}; "
          f"Device90 lifecycle=8 checks PASS; FOV lifecycle=get/set/reset/invalid PASS; "
          f"DataManager lifecycle=8 RPCs PASS; "
          f"Prefs lifecycle=get/set/prefix/reject/atomic PASS; "
          f"S5-B task.events delta/parity + task.log tail PASS")
finally:
    proc.stdin.close()
    proc.wait(timeout=10)
    assert proc.returncode == 0, proc.stderr.read()
