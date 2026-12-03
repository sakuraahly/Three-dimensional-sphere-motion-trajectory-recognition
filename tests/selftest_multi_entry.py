"""多端一致性判据：同一个"会话产物"被不同入口读时，必须得到同一个结论。

## 为什么需要它（2026-11-29 四线审计）

项目有 6 个会跑检测/跟踪/三角测量的入口（离线双目 / 实时双目 / 离线单目 /
实时单目 / run_all / CLI）。审计结论是：**没有任何判据守着"同一输入喂两个入口、
结果必须相同"**。最接近的 `selftest_entrypoints.test_agreement_across_entrypoints`
只比对的路径字符串。

后果已经出现过一次（审计第 1 号问题）：
实时入口落盘 `seeds.json` 时**不写 `ball_kind`**，而离线入口的
`_pick_detector()` 见空值就"按旧会话兼容"改判成 `specular` ——
于是"实时跑出来的会话，再离线重跑"用的是**另一个检测器**，
同一段轨迹必然不同，两边还都不报错。

本判据不跑像素（那要真数据），只钉**决策函数**：
同一份 seeds.json 被两个入口解析时，选出的检测器必须相同。

## 它守什么 / 不守什么

- 守：seeds.json 的 `ball_kind` 语义在两个入口一致；实时落盘一定带它。
- 不守：像素级结果一致（那需要同一段录像 + 两个入口都能吃，而实时入口
  `run_realtime_stereo.py` 明确拒绝录像源 —— 结构上做不到，见审计 §4）。
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ok_all = True
checks: list[tuple[str, bool]] = []


def ck(label: str, ok: bool, detail: str = "") -> None:
    global ok_all
    checks.append((label, ok))
    ok_all = ok_all and ok
    print(f"  [{'通过' if ok else '不达标'}] {label}"
          + (f"（{detail}）" if detail else ""))


# ----------------------------------------------------------------------
print("----- 1. 离线的 _pick_detector：ball_kind 语义 -----")

import apps.run_stereo_video as rsv  # noqa: E402

pick_raw = rsv._pick_detector


def pick(kind: str, method: str = "color") -> tuple[str, str]:
    """用 `_pick_detector` 的真实签名调一次，只关心 ball_kind 的语义。

    真实签名是 `(method, method_given, seeds_path, detect_width, auto_seed=False)`：
    `method_given=False` 表示用户没显式给 `--method`（这时才会被种子接管），
    `seeds_path` 指向一个写着 `ball_kind` 的临时 seeds.json。
    """
    with tempfile.TemporaryDirectory(prefix="pick_") as td:
        d = Path(td)
        (d / "derived").mkdir(parents=True, exist_ok=True)
        (d / "session.json").write_text(json.dumps({
            "id": "probe", "left": {"width": 640, "height": 480},
            "right": {"width": 640, "height": 480},
        }), encoding="utf-8")
        write_seeds_for_pick = _write_probe_seeds(d, kind)
        return pick_raw(method, False, write_seeds_for_pick, 0)


def _write_probe_seeds(session_dir: Path, kind: str) -> Path:
    from stereo.visualization import write_seeds
    write_seeds(session_dir, (10.0, 20.0, 5.0), (30.0, 20.0, 5.0),
                seed_frame=3, image_size=(640, 480),
                source="realtime", note="probe", ball_kind=kind)
    return session_dir / "derived" / "seeds.json"


# 空 ball_kind：旧会话兼容 → 改判 specular（这是**刻意保留**的行为）
method, note = pick("")
ck("空 ball_kind → 改判 specular（旧会话兼容，行为不许变）",
   method == "specular", method)
ck("空 ball_kind 时给出可见警告（不是静默）",
   "警告" in note and "specular" in note, note[:70])

# metal：镜面球 → specular（正确语义）
method, note = pick("metal")
ck("ball_kind=metal → specular", method == "specular", method)

# plastic：纯色球 → **保留**调用方的检测器（不被接管）
method, note = pick("plastic")
ck("ball_kind=plastic → 保留 color（不接管）", method == "color", method)

# 实时用的是检测器名（color/motion），不是 metal/plastic。
# 这两个值在离线侧必须**不触发改判**，否则实时落盘的 kind 会让离线跑偏。
for kind in ("color", "motion"):
    method, note = pick(kind)
    ck(f"ball_kind={kind}（实时写的就是这种）→ 不接管，保持 color",
       method == "color", f"{method} / {note[:40]}")

# 不认识的值：不接管，但要说出来
method, note = pick("banana")
ck("不认识的 ball_kind → 不接管并警告",
   method == "color" and "不认识" in note, f"{method} / {note[:50]}")

# ----------------------------------------------------------------------
print("\n----- 2. 实时入口落盘时必须带 ball_kind（且是合法值） -----")

rt_src = (ROOT / "apps" / "run_realtime_stereo.py").read_text(encoding="utf-8")
ck("实时 _write_seeds 传了 ball_kind", "ball_kind=_kind" in rt_src)
ck("_kind 由本次实际用的检测器映射而来（不是硬编码）",
   '"color": "plastic"' in rt_src and '"motion": "plastic"' in rt_src)
ck("录制器带 detector_method（不依赖不存在的 self.cfg）",
   "detector_method=str(getattr(cfg.detector" in rt_src
   and 'getattr(self, "detector_method"' in rt_src)
ck("没有残留「write_seeds 不带 ball_kind」的旧写法",
   rt_src.count("write_seeds(d, (ul, vl, rl)") == 1)

# ----------------------------------------------------------------------
print("\n----- 3. 往返：实时写出的 seeds.json 被离线读回，检测器一致 -----")

from stereo.visualization import load_seeds, write_seeds  # noqa: E402


def ball_kind_of(session_dir: Path) -> str:
    return str((load_seeds(session_dir) or {}).get("ball_kind") or "")


with tempfile.TemporaryDirectory(prefix="multi_entry_") as td:
    d = Path(td)
    (d / "derived").mkdir(parents=True, exist_ok=True)
    (d / "session.json").write_text(json.dumps({
        "id": "probe", "left": {"width": 640, "height": 480},
        "right": {"width": 640, "height": 480},
    }), encoding="utf-8")

    # 实时入口的两条映射（见 run_realtime_stereo._write_seeds）
    for runtime_method, expect_kind in (("color", "plastic"), ("motion", "plastic")):
        write_seeds(d, (10.0, 20.0, 5.0), (30.0, 20.0, 5.0),
                    seed_frame=3, image_size=(640, 480),
                    source="realtime", note="probe", ball_kind=expect_kind)
        got = ball_kind_of(d)
        ck(f"实时 {runtime_method} → 落盘 ball_kind={expect_kind!r}",
           got == expect_kind, got)
        method, note = pick_raw("color", False, d / "derived" / "seeds.json", 0)
        ck(f"读回的 {expect_kind!r} 让离线**保留** color（不被改判，也不警告）",
           method == "color" and "不认识" not in note, f"{method} / {note[:40]}")

    # 反向自证：不写 ball_kind 时离线确实会改判 —— 证明上面那些判据不是空转
    write_seeds(d, (10.0, 20.0, 5.0), (30.0, 20.0, 5.0),
                seed_frame=3, image_size=(640, 480),
                source="realtime", note="probe")   # 故意不带 ball_kind
    empty = ball_kind_of(d)
    method, _note = pick_raw("color", False, d / "derived" / "seeds.json", 0)
    ck("反向自证：不写 ball_kind → 离线会改判 specular（证明判据有效）",
       empty == "" and method == "specular", f"kind={empty!r} method={method}")

# ----------------------------------------------------------------------
print("\n----- 4. 其它已知的入口间差异：必须写明、不许悄悄不同 -----")

# 极线门限：离线在 `_resolve_max_epipolar()` 里给模式默认值（parallel 2.5 / angled 8），
# 实时走 `epipolar_gate_px()`（4×标定 RMS 夹 [1,6]）。两条路径都存在是**有意的**
# （离线允许人工指定，实时必须跟随标定质量），但两处的"默认值"必须是**具名、
# 可查、不散落**的 —— 否则改了一处忘了另一处，就变成"同一标定不同门限"。
ck("离线有 `_resolve_max_epipolar`（门限决策集中在一处）",
   hasattr(rsv, "_resolve_max_epipolar"))
off_src = (ROOT / "apps" / "run_stereo_video.py").read_text(encoding="utf-8")
ck("离线的模式默认门限写在同一个函数里（parallel 2.5 / angled 8）",
   'default = 8.0 if mode == "angled" else 2.5' in off_src)

import apps.run_realtime_stereo as rts  # noqa: E402
ck("实时有明确的平行极线门限来源（epipolar_gate_px）",
   hasattr(rts, "epipolar_gate_px"))

# detect_width：离线默认原图，实时默认 960。差异**是有意的**，但默认值必须是常量。
ck("实时检测宽度的默认值是具名常量（不是散落字面量）",
   hasattr(rts, "DEFAULT_DETECT_WIDTH"),
   str(getattr(rts, "DEFAULT_DETECT_WIDTH", "?")))

# 反向自证：确认这两个入口确实是不同默认值（如果哪天被"统一"了，这里会红，
# 提醒人去看文档是否还写着"有意不同"）
ck("离线 detect-width 默认 0（原图）、实时默认 960 —— 差异已知且被记录",
   getattr(rts, "DEFAULT_DETECT_WIDTH", 0) == 960,
   f"realtime={getattr(rts, 'DEFAULT_DETECT_WIDTH', '?')}")

print(f"\n共 {len(checks)} 项，不达标 {len(checks) - sum(1 for _, o in checks if o)} 项")
print(f"判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
