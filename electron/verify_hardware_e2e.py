"""Real daemon, live UVC and disposable lifecycle verification."""

import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def main():
    from calib.device90_session import Device90Frame, load_device90_draft, write_device90_draft

    checks = 0
    with tempfile.TemporaryDirectory(prefix="sphere-hardware-e2e-") as tmp:
        base = Path(tmp)
        token = "hardware-e2e-token"
        env = {**os.environ, "SM_DAEMON_TOKEN": token,
               "SPHERE_TASK_REGISTRY": str(base / "logs" / "_registry.jsonl")}
        proc = subprocess.Popen(
            [sys.executable, "-B", str(ROOT / "apps/daemon/server.py"), "--watch-stdin"],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            ready = json.loads(proc.stdout.readline())
            assert ready["ok"] and ready["port"] > 0, ready

            def rpc(method, params=None):
                body = json.dumps({"jsonrpc": "2.0", "id": method, "method": method,
                                   "params": params or {}}).encode()
                request = urllib.request.Request(
                    f"http://127.0.0.1:{ready['port']}/rpc", body,
                    {"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    result = json.load(response)
                assert result["ok"], (method, result)
                return result["data"]

            devices = rpc("camera.list")["devices"]
            assert devices and any("Integrated Camera" in str(d) for d in devices), devices
            checks += 1
            # A file snapshot also proves that the same encoder is usable without hardware.
            import cv2
            import numpy as np
            image = base / "board.png"
            board = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.drawChessboardCorners(board, (8, 5), np.array(
                [[[40 + x * 60, 40 + y * 60]] for y in range(5) for x in range(8)],
                dtype=np.float32), True)
            assert cv2.imwrite(str(image), board)
            for args in ({"source": str(image)}, {"camera": "2"}):
                snap = rpc("media.snapshot", args)
                assert snap["ok"], snap
                jpeg = base64.b64decode(snap["jpeg_b64"], validate=True)
                assert jpeg[:2] == b"\xff\xd8" and len(jpeg) > 2000, len(jpeg)
                assert snap["width"] > 0 and snap["height"] > 0
                assert snap["byte_length"] == len(jpeg)
                checks += 1
                if "camera" in args:
                    print(f"LIVE camera=2 resolution={snap['width']}x{snap['height']} jpeg_bytes={len(jpeg)}")
            assert rpc("media.snapshot", {"source": str(base / "missing.png")})["error"] == "source_unavailable"
            assert rpc("media.preview.status")["active"] == 0
            assert rpc("media.preview.stop_all")["active"] == 0
            checks += 1

            d90 = base / "device90"
            d90.mkdir()
            args = {"root": str(d90)}
            created = rpc("device90.session.create", {**args, "left_cam": "left",
                "right_cam": "right", "cols": 8, "rows": 5, "square": 25, "step_mm": 25})
            assert created["capture_schema"] == 2 and rpc("device90.session.status", args) == created
            path = d90 / "session.json"
            draft = load_device90_draft(path)
            draft.stages["A"].frames.append(Device90Frame(0, 0, "left/board.png"))
            draft.awaiting_move = True
            write_device90_draft(path, draft)
            assert rpc("device90.session.advance", {**args, "delta_d_mm": 25})["k"] == 1
            assert rpc("device90.session.finish_segment", args)["status"] == "本段已结束"
            switched = rpc("device90.session.switch_b", {**args, "confirmed_reset_and_rotate": True})
            assert switched["active_segment"] == "B" and switched["capture_schema"] == 2
            assert json.loads(path.read_text(encoding="utf-8"))["device90"]["capture_schema"] == 2
            checks += 1

            root = base / "data" / "stereo"
            session = root / "20260101-010101"
            session.mkdir(parents=True)
            (session / "session.json").write_text(json.dumps({
                "schema": "sphere-stereo-session", "version": 1, "id": session.name,
                "created": "2026-01-01 01:01:01", "label": "before", "notes": "",
                "left": {"role": "left", "video": "left.mkv", "frame_count": 12},
                "right": {"role": "right", "video": "right.mkv", "frame_count": 12},
            }), encoding="utf-8")
            common = {"root": str(root), "rel_path": session.name}
            assert rpc("data.sessions.list", {"root": str(root)})["total"] == 1
            assert rpc("data.session.inspect", common)["label"] == "before"
            assert rpc("data.session.rename", {**common, "label": "after"})["label"] == "after"
            archive = base / "export.zip"
            assert rpc("data.session.export", {**common, "dest_zip": str(archive)})["mode"] == "zip"
            with zipfile.ZipFile(archive) as zf:
                assert any(n.endswith("session.json") for n in zf.namelist())
            trashed = rpc("data.session.trash", common)
            assert not session.exists() and rpc("data.sessions.list", {"root": str(root)})["total"] == 0
            assert rpc("data.session.restore", {"root": str(root),
                "trash_rel_path": trashed["rel_path"]})["restored"] == 1
            assert (session / "session.json").is_file()
            checks += 1
            calib_dir = base / "config" / "calib"
            calib_dir.mkdir(parents=True)
            shutil.copy2(ROOT / "config/calib/平行装置.npz", calib_dir / "平行装置.npz")
            assert rpc("data.calibs.list", {"root": str(base)})["total"] >= 1
            checks += 1

            registry = Path(env["SPHERE_TASK_REGISTRY"])
            registry.parent.mkdir(parents=True, exist_ok=True)
            key = "hardware-e2e-action"
            stamp = rpc("task.events")["stamp"]
            now = time.time()
            for record in (
                {"key": key, "kind": "action", "op": "start", "title": "hardware audit",
                 "owner": "verify", "source": "integration", "started": now,
                 "meta": {"purpose": "audit"}},
                {"key": key, "kind": "action", "op": "end", "title": "hardware audit",
                 "owner": "verify", "source": "integration", "started": now,
                 "ended": now + 0.01, "exit_code": 0, "status": "完成"},
            ):
                with registry.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            events = rpc("task.events", {"since_stamp": stamp})
            assert any(t["key"] == key for t in events["tasks"]), events
            log = rpc("task.log", {"key": key})
            assert log["synthetic"] is True and "任务键" in log["text"] and "hardware audit" in log["text"]
            checks += 1
            print(f"PASS checks={checks} temp_cleanup=pending")
        finally:
            proc.stdin.close()
            proc.wait(timeout=15)
            assert proc.returncode == 0, proc.stderr.read()
    print(f"PASS checks={checks} temp_cleanup=complete daemon_exit=0")


if __name__ == "__main__":
    main()
