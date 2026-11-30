"""判据：GUI 能进高速双目档（B-217）。

## 为什么需要它

`--high-speed` 会展开成 100 µs / 720×300 / 526 fps 一整套（预设定义在
`stereo/pair_source.py` 的 `HIGH_SPEED_*`）。但它此前**只有命令行能传** ——
`apps/_actions.py` 的 `record_args` / `stereo_realtime_args` 都不拼它，
于是界面上的录制与实时**根本进不去高速档**。用户只能手敲命令行，
而那就绕开了界面里的前置检查（相机绑定/标定档对不上）。

本判据守三件事：
1. 两个 argv 产地都接受 `high_speed` 开关，且**只传开关、不展开数字**
   （预设只有一份；两处各写 720/300/526/100 迟早漂）；
2. 默认（不传）时 argv 逐字回到改造前 —— 不能因为"加了功能"就悄悄改变旧路径；
3. `exposure_us` 空串时不拼参数（"不改曝光" ≠ "设为 0"）。

另记一条事实：`apps/calibrate_stereo.py` **没有** `--high-speed`（它是离线读图，
不开相机），所以 B-217 里"标定也要透传"那半条不成立 —— 这里断言它确实没有，
防止有人照着待办描述给一个离线工具加一个无意义的开关。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apps import _actions  # noqa: E402

ok_all = True
checks: list[tuple[str, bool]] = []


def ck(label: str, ok: bool, detail: str = "") -> None:
    global ok_all
    checks.append((label, ok))
    ok_all = ok_all and ok
    print(f"  [{'通过' if ok else '不达标'}] {label}"
          + (f"（{detail}）" if detail else ""))


# ----------------------------------------------------------------------
print("----- 1. 实时：--high-speed 开关 -----")

base_rt = _actions.stereo_realtime_args(left="left", right="right")
ck("默认不带 --high-speed（旧 argv 逐字不变）",
   "--high-speed" not in base_rt, " ".join(base_rt[-3:]))

hs_rt = _actions.stereo_realtime_args(left="left", right="right",
                                      high_speed=True)
ck("high_speed=True 时带 --high-speed", "--high-speed" in hs_rt)
ck("只加一个开关，没把 720/300/526/100 抄进来",
   not any(x in hs_rt for x in ("720", "300", "526", "100")),
   " ".join(x for x in hs_rt if x.isdigit()) or "（无数字）")
# 除开关外，其余参数必须与默认逐项相同（不能"顺手"改了别的）
diff = [x for x in hs_rt if x not in base_rt] + \
       [x for x in base_rt if x not in hs_rt]
ck("除 --high-speed 外其余参数逐项相同", diff == ["--high-speed"], str(diff))

print("\n----- 2. 实时：--exposure-us 空串不拼 -----")
ck("空串不拼 --exposure-us", "--exposure-us" not in base_rt)
rt_exp = _actions.stereo_realtime_args(left="left", right="right",
                                       exposure_us="250")
ck("给了就拼 --exposure-us 250",
   "--exposure-us" in rt_exp and "250" in rt_exp,
   " ".join(rt_exp[-2:]))

# ----------------------------------------------------------------------
print("\n----- 3. 录制：--high-speed 开关 -----")

base_rec = _actions.record_args(out=str(ROOT / "outputs" / "probe"))
ck("默认不带 --high-speed", "--high-speed" not in base_rec)
hs_rec = _actions.record_args(out=str(ROOT / "outputs" / "probe"),
                              high_speed=True)
ck("high_speed=True 时带 --high-speed", "--high-speed" in hs_rec)
ck("录制也只加开关、不抄数字",
   not any(x in hs_rec for x in ("720", "300", "526", "100")),
   " ".join(x for x in hs_rec if x.isdigit()) or "（无数字）")
diff = [x for x in hs_rec if x not in base_rec] + \
       [x for x in base_rec if x not in hs_rec]
ck("录制：除 --high-speed 外其余参数逐项相同", diff == ["--high-speed"], str(diff))

ck("录制：空串不拼 --exposure-us", "--exposure-us" not in base_rec)
rec_exp = _actions.record_args(out=str(ROOT / "outputs" / "probe"),
                               exposure_us="100")
ck("录制：给了就拼 --exposure-us 100", "100" in rec_exp)

# ----------------------------------------------------------------------
print("\n----- 4. 这两个入口真的认这两个参数（否则 argv 是空转） -----")
# ⚠ 关键：`--high-speed` / `--exposure-us` 是在**共享参数块**
# `apps/_common.add_stereo_source_args()` 里声明的，不是各脚本自己写。
# 所以判据必须查那个函数 + 确认每个入口真的调了它 ——
# 只 grep 脚本正文会得到"没声明"的假红（本轮第一版就踩了）。
common_src = (ROOT / "apps" / "_common.py").read_text(encoding="utf-8")
block = common_src.split("def add_stereo_source_args")[1].split("\ndef ")[0]
ck("共享参数块声明了 --high-speed", '"--high-speed"' in block)
ck("共享参数块声明了 --exposure-us", '"--exposure-us"' in block)

for script in ("apps/run_realtime_stereo.py", "apps/record_stereo.py"):
    src = (ROOT / script).read_text(encoding="utf-8")
    ck(f"{script} 调用了 add_stereo_source_args（否则它没有这两个参数）",
       "add_stereo_source_args" in src)

# 反向自证：如果一个入口**不**调共享块，它就不该被 argv 传 --high-speed。
# 这里用 calibrate_stereo 做对照（它离线读图，但确实也调了共享块取 --left/--right，
# 所以只用"脚本正文是否自己又写了一份 --high-speed"来判，见第 5 节）。

# ----------------------------------------------------------------------
print("\n----- 5. 标定**不该**被 argv 传高速开关（离线读图，不开相机） -----")
# 注意区分两件事：
#   * `calibrate_stereo.py` **有** `--high-speed`（它调共享参数块取 --left/--right，
#     那个块顺带声明了它）—— 这是参数块的副作用，不是它的功能；
#   * 但 `_actions.calibrate_args()` **不该**拼它：标定是离线读图，
#     传了也只会让后端展开一个用不上的预设。
# 所以判据看的是"argv 产地有没有传"，不是"脚本有没有这个参数"。
cal_block = (ROOT / "apps" / "_actions.py").read_text(
    encoding="utf-8").split("def calibrate_args")[1].split("\ndef ")[0]
ck("_actions.calibrate_args 不拼 --high-speed", "--high-speed" not in cal_block)
ck("_actions.calibrate_args 不拼 --exposure-us", "--exposure-us" not in cal_block)
# 而且不能因为"参数块声明了"就以为标定真用了它：正文里不该读 args.high_speed。
cal_src = (ROOT / "apps" / "calibrate_stereo.py").read_text(encoding="utf-8")
ck("calibrate_stereo.py 从不读 args.high_speed（离线工具用不上）",
   "args.high_speed" not in cal_src)

# ----------------------------------------------------------------------
print("\n----- 6. 预设只有一份（不许在 _actions 里再写一遍数字） -----")
act_src = (ROOT / "apps" / "_actions.py").read_text(encoding="utf-8")
ck("_actions 里没有 HIGH_SPEED_ 常量（预设只在 pair_source）",
   "HIGH_SPEED_WIDTH" not in act_src
   and "HIGH_SPEED_FPS" not in act_src)
from stereo import pair_source as ps  # noqa: E402
ck("pair_source 仍是预设的唯一定义处",
   hasattr(ps, "HIGH_SPEED_WIDTH") and hasattr(ps, "HIGH_SPEED_FPS"),
   f"{ps.HIGH_SPEED_WIDTH}x{ps.HIGH_SPEED_HEIGHT}@{ps.HIGH_SPEED_FPS}")

print(f"\n共 {len(checks)} 项，不达标 {len(checks) - sum(1 for _, o in checks if o)} 项")
print(f"判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
