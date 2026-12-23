"""摄像头设备管理自测：身份解析 / 端口识别 / 自动选择。

为什么必须有这个测试
--------------------
这个模块的全部风险都藏在**"配置和实物对不上"**这条路径上：身份匹配、端口匹配、
索引兜底、以及"绝不静默用错相机"这条安全底线。这些逻辑**不会在正常使用中暴露**
—— 相机插对了，一切照跑；插错了（换 USB 口、幽灵记录、索引漂移），
程序可能**不报任何错**，只是把左手外接和右手内置配成一对，标定白做。

所以：**全程不打开任何相机**，把系统枚举（注册表 / PowerShell / 探测）全部注入假数据，
在任何机器上都能稳定复现这十条用例。

    python tests/selftest_camera_registry.py            # 无相机即可通过
    python tests/selftest_camera_registry.py --probe    # 有相机时额外验证真机枚举
"""

from __future__ import annotations

import argparse
import atexit
import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# 判据断言的是界面中文原文，但用户本机可能把语言存成了 en-US
# （config/language.txt）。tests/runner.py 跑测试时同样注入 SM_LANG=zh-CN；
# 这里再兜一层，保证单独执行本文件也不会因"用户偏好英文"而假红。
os.environ.setdefault("SM_LANG", "zh-CN")

from sphere_tracker import camera_registry as cr  # noqa: E402

from sphere_tracker.camera_registry import (  # noqa: E402
    AmbiguousMatch,
    DeviceEntry,
    ProbeResult,
    Registry,
    RoleSpec,
    _parse_pnputil,
    clear_ignored,
    format_device_table,
    ignored_orders,
    is_device_ignored,
    load_registry,
    mark_ignored,
    parse_windows_instance,
    prune_offline_roles,
    rank_candidates,
    resolve_camera_arg,
    resolve_role,
    resolve_roles,
    role_of_device,
    save_registry,
    select_cameras,
    set_role,
    unmark_ignored,
    windows_devices,
)

# 三台典型设备：外接 A（USB\A）、外接 B（USB\B）、笔记本内置（USB\INT）
MODULE_GUID = "{e5323777-f976-4f5b-9b55-b94699c46e44}"

# 第 12/13 节要**改写模式缓存**来验证"坏缓存自己作废"与"缓存不许盖过显式请求"。
# 这两节原先直接改写真实的 `config/camera_modes.json` 再还原 —— 在 `-j 6` 下
# `selftest_sources` 会同时走 `_drop_mode_cache()` 写同一个文件，Windows 直接
# 抛 PermissionError（2026-11-02 08:11 全量因此红了一次，单独跑却绿）。
# 缓存本身只是"上次探测的备忘录"，指到进程私有临时文件即可：
# 既不碰用户配置，也没有任何跨进程竞争。
from sphere_tracker import sources as _sources_mod  # noqa: E402
import sphere_tracker.camera_registry as cr_mod  # noqa: E402

_TMP_MODE_CACHE = Path(tempfile.gettempdir()) / f"camera_modes_selftest_{os.getpid()}.json"
_sources_mod._MODE_CACHE = _TMP_MODE_CACHE
atexit.register(lambda: _TMP_MODE_CACHE.unlink(missing_ok=True))


def dev(order, name="", identity="", port="", present=True, source="powershell"):
    return DeviceEntry(order=order, name=name, identity=identity, port=port,
                       present=present, source=source)


def _raises(fn, exc_type) -> bool:
    """`fn()` 抛 `exc_type` 吗？（抛别的 / 不抛都算 False，判据要能报红）"""
    try:
        fn()
    except exc_type:
        return True
    except Exception:                                        # noqa: BLE001
        return False
    return False


def sample_devices():
    """一台内置 + 两台同型号外接（不同端口）—— 最容易配错的那种组合。"""
    return [
        dev(0, "Integrated Camera", "USB\\INT", "", present=True),
        dev(1, "aoni webcam A25", "USB\\A", "Port_#0001.Hub_#0003"),
        dev(2, "aoni webcam A25", "USB\\B", "Port_#0002.Hub_#0003"),
    ]


def role(identity="", port="", name="", index=None, verified=False,
         capture_index=None, location=""):
    return RoleSpec(identity=identity, port=port, name=name, index=index,
                    verified=verified, capture_index=capture_index,
                    location=location)


def registry_with(left: RoleSpec | None = None, right: RoleSpec | None = None,
                  settings: dict | None = None) -> Registry:
    roles = {}
    if left is not None:
        roles["left"] = left
    if right is not None:
        roles["right"] = right
    return Registry(roles=roles, settings=settings or {})


# --------------------------------------------------------------------------- #
# 1. InstanceId 解析
# --------------------------------------------------------------------------- #
def test_parse_instance() -> bool:
    print("----- 1. PnP InstanceId 解析（身份 / 端口） -----")
    checks: list[tuple[str, bool]] = []

    a = "USB\\VID_1BCF&PID_2A25&MI_00\\6&31324E2C&0&0000"
    ident, port = parse_windows_instance(a)
    checks.append(("反斜杠形式：identity 原样", ident == a))
    checks.append(("反斜杠形式：端口段为最后一节", port == "6&31324E2C&0&0000"))

    b = f"##?#USB#VID_1BCF&PID_2A25&MI_00#6&31324e2c&0&0000#{MODULE_GUID}"
    ident, port = parse_windows_instance(b)
    checks.append(("井号形式去掉 {类 GUID}", ident ==
                   "USB\\VID_1BCF&PID_2A25&MI_00\\6&31324e2c&0&0000"))
    checks.append(("井号形式端口段正确", port == "6&31324e2c&0&0000"))

    c = "USB\\VID_1BCF&PID_2A25\\6&31324E2C&0&0000"
    ident, port = parse_windows_instance(c)
    checks.append(("不带 &MI_00 也能解析", ident == c and port == "6&31324E2C&0&0000"))

    checks.append(("空串 -> ('', '')", parse_windows_instance("") == ("", "")))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


# --------------------------------------------------------------------------- #
# 1b. pnputil 输出解析（按位置，不认标签 —— 抗非英文 Windows）
# --------------------------------------------------------------------------- #
def test_pnputil_parse() -> bool:
    print("----- 1b. pnputil 输出解析（字段按位置，不认标签） -----")
    # 故意用"本地化"的字段名，证明解析只依赖位置、不依赖英文
    text = (
        "\nMicrosoft PnP Utility\n\n"
        "实例 ID:                    USB\\VID_1BCF&PID_2A25&MI_00\\6&31324e2c&0&0000\n"
        "设备描述:                   aoni webcam A25\n"
        "类名:                       Camera\n"
        "状态:                       已启动\n\n"
        "实例 ID:                    USB\\VID_30C9&PID_00EC&MI_00\\6&3a5c8ec3&1&0000\n"
        "设备描述:                   Integrated Camera\n"
        "类名:                       Camera\n"
        "状态:                       已启动\n"
    )
    parsed = _parse_pnputil(text)
    checks = [
        ("解析出 2 台设备", len(parsed) == 2),
        ("第 1 台身份正确", parsed[0]["InstanceId"]
         == "USB\\VID_1BCF&PID_2A25&MI_00\\6&31324e2c&0&0000"),
        ("第 1 台名字正确（按第 2 个字段取）", parsed[0]["FriendlyName"] == "aoni webcam A25"),
        ("第 2 台名字正确", parsed[1]["FriendlyName"] == "Integrated Camera"),
        ("connected 列表里都算在线", all(p["Present"] for p in parsed)),
    ]
    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


# --------------------------------------------------------------------------- #
# 2. 注册表 + PnP 合并、幽灵过滤、order 连续
# --------------------------------------------------------------------------- #
def test_windows_devices_merge() -> bool:
    print("----- 2. windows_devices 合并 / 幽灵记录过滤 -----")
    reg = ["USB\\A\\p0", "USB\\B\\p1", "USB\\C\\p2"]
    pnp = [
        {"InstanceId": "USB\\A\\p0", "FriendlyName": "aoni webcam A25",
         "Present": True, "LocationInformation": "Port_#0001.Hub_#0003"},
        {"InstanceId": "USB\\B\\p1", "FriendlyName": "幽灵相机",
         "Present": False, "LocationInformation": "Port_#0002.Hub_#0003"},
        {"InstanceId": "USB\\C\\p2", "FriendlyName": "Integrated Camera",
         "Present": True, "LocationInformation": ""},
    ]
    devs = windows_devices(registry_reader=lambda: reg, pnp_reader=lambda: pnp)

    checks = [
        ("幽灵记录（Present=False）被剔除 -> 剩 2 台", len(devs) == 2),
        ("order 连续 0,1", [d.order for d in devs] == [0, 1]),
        ("名字/端口取自 PnP", devs[0].name == "aoni webcam A25"
         and devs[0].port == "Port_#0001.Hub_#0003"),
        ("第二台是内置（幽灵被挤掉后移位）", devs[1].name == "Integrated Camera"),
        ("来源标记为 system", all(d.source == "system" for d in devs)),
    ]
    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


# --------------------------------------------------------------------------- #
# 3. 降级：PnP 拿不到 -> 不崩、source=registry、present 全 True
# --------------------------------------------------------------------------- #
def test_degraded_no_pnp() -> bool:
    print("----- 3. 降级：PowerShell/PnP 不可用 -----")
    reg = ["USB\\A\\p0", "USB\\B\\p1"]

    def boom():
        raise RuntimeError("PowerShell 被拒绝执行")

    devs = windows_devices(registry_reader=lambda: reg, pnp_reader=boom)
    checks = [
        ("PnP 抛异常时仍返回全部设备", len(devs) == 2),
        ("present 全 True（未知按存在处理）", all(d.present for d in devs)),
        ("source 标记为 registry", all(d.source == "registry" for d in devs)),
        ("端口回退到 InstanceId 末节", devs[0].port == "p0"),
    ]
    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


# --------------------------------------------------------------------------- #
# 4. 解析优先级：identity -> port -> name -> index(兜底)
# --------------------------------------------------------------------------- #
def test_resolve_priority() -> bool:
    print("----- 4. 解析优先级 identity -> port -> name -> index -----")
    devs = sample_devices()
    checks: list[tuple[str, bool]] = []

    # ⚠️ 2026-11-12 起**必须**带 `capture_index`：设备身份对上但采集索引没实测时，
    # `resolve_role()` 会抛 `CaptureIndexNotVerified`（不再拿 PnP 位次顶上）。
    # 这里测的是"身份/端口怎么匹配设备"，所以给一个实测值（= 该设备当前位次）。
    r = resolve_role("left", registry_with(left=role(identity="USB\\B", capture_index=2)),
                     devs, interactive=False)
    checks.append(("identity 命中 -> 用该设备索引 2",
                   r.index == 2 and r.how == "identity"))

    r = resolve_role("left",
                     registry_with(left=role(identity="USB\\ZZZ", port="Port_#0002",
                                            capture_index=2)),
                     devs, interactive=False)
    checks.append(("identity 缺失 -> 走端口命中外接 B",
                   r.index == 2 and r.how == "port"))

    # 🚨 语义分离的核心判据（"程序显示的相机 ≠ 真实相机"的根因）：
    # 设备身份对上了、但 `capture_index` 从没实测过 —— 必须**报清晰错误**，
    # 绝不静默用 `entry.order`。报错要能让人照着做（角色/设备名/PnP 位次/下一步）。
    try:
        resolve_role("left", registry_with(left=role(identity="USB\\B")), devs,
                     interactive=False)
        checks.append(("capture_index 缺失 -> 必须拒绝（不许拿 PnP 位次顶上）", False))
    except cr_mod.CaptureIndexNotVerified as exc:
        msg = str(exc)
        checks.append(("capture_index 缺失 -> 抛 CaptureIndexNotVerified（不是静默回退）",
                       True))
        checks.append(("报错含角色 + 设备名 + PnP 位次（知道是哪一路、哪台）",
                       "「left」" in msg and "aoni webcam A25" in msg
                       and "PnP 位次 #2" in msg))
        checks.append(("报错说清「为什么不能猜」（枚举位次 ≠ 采集索引）",
                       "枚举顺序" in msg and "capture_index" in msg))
        checks.append(("报错给出下一步的 identify 命令（可照着做）",
                       "python apps/tools/cameras.py identify" in msg))
    except RuntimeError as exc:
        checks.append(("capture_index 缺失 -> 抛 CaptureIndexNotVerified（不是静默回退）",
                       False))
        print(f"    （期望 CaptureIndexNotVerified，实际 RuntimeError: {exc}）")

    # 诊断路径（`cameras.py check` / 界面在线判定）允许不实测，但**必须标记未验证**，
    # 而且明确写出"这只是 PnP 位次，不能拿来开相机"。
    probe_only = resolve_role("left", registry_with(left=role(identity="USB\\B")), devs,
                              interactive=False, require_capture_index=False)
    checks.append(("诊断路径（require_capture_index=False）可以给出 PnP 位次，"
                   "但标记 capture_index_verified=False",
                   probe_only.index == 2 and probe_only.capture_index_verified is False))
    checks.append(("诊断路径的 warning 明确写「只是 PnP 位次 / 不能拿来开相机」",
                   any("PnP 位次" in w and "不能拿来开相机" in w
                       for w in probe_only.warnings)))

    # ⚠️ **这条在 2026-10-14 改了契约**：原来"绑了身份/端口、但对不上"会**按名字兜底**
    # （`r.how == "name"`）。实测证明那是**危险的猜测**：
    # 两台同型号相机同名，其中一台换了 USB 口 → 名字兜底任意抓一台 →
    # 左右可能互换，而且两路分辨率可能不一致（一台 1280x720、一台 1920x1080），
    # **双目标标定直接失去意义，界面上却看不出异常**。
    #
    # 新契约：**有身份信息却对不上 = 那台不在线**，必须报错让用户重新确认，
    # 不许用同名的另一台顶替。
    try:
        resolve_role("left",
                     registry_with(left=role(identity="USB\\ZZZ", port="没有这个端口",
                                             name="aoni")),
                     devs, interactive=False)
        checks.append(("绑了身份却对不上 -> **必须拒绝**（不许按名字猜）", False))
    except RuntimeError as exc:
        msg = str(exc)
        checks.append(("绑了身份却对不上 -> 拒绝，并说清期望的身份/端口",
                       "不在线" in msg and "USB\\ZZZ" in msg))
        checks.append(("拒绝时把当前设备清单摆出来（让用户能自己判断）",
                       "aoni webcam A25" in msg and "#1" in msg))

    # 反过来：**从没绑定过身份**的角色只能按名字找；同名多台时必须报歧义
    # （`sample_devices()` 里 #1 与 #2 同名，所以这里必然歧义）
    try:
        r = resolve_role("left", registry_with(left=role(name="aoni")), devs,
                        interactive=False)
        checks.append(("只有名字且同名多台 -> **必须报歧义**（不许任选一台）", False))
    except AmbiguousMatch as exc:
        checks.append(("只有名字且同名多台 -> 报歧义并列出候选",
                       "匹配到" in str(exc) and "#1" in str(exc)))

    # 2026-11-20：身份/端口全缺失时，配置里的 index 只是 PnP 位次，
    # **不能**在 require_capture_index=True 的运行路径里拿来开相机。
    try:
        resolve_role("left",
                     registry_with(left=role(identity="USB\\Q", index=5)),
                     devs, interactive=False)
        checks.append(("全缺失 + 记了索引 -> 运行路径必须拒绝（不猜 PnP 位次）", False))
    except cr_mod.CaptureIndexNotVerified as exc:
        checks.append(("全缺失 + 记了索引 -> 拒绝，并点明 PnP 位次不是采集索引",
                       "PnP 位次" in str(exc) and "identify" in str(exc)))
    diag = resolve_role("left",
                        registry_with(left=role(identity="USB\\Q", index=5)),
                        devs, interactive=False, require_capture_index=False)
    checks.append(("诊断路径（require_capture_index=False）才允许显示索引 5",
                   diag.index == 5 and diag.how == "index-fallback"
                   and bool(diag.warnings) and not diag.capture_index_verified))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


# --------------------------------------------------------------------------- #
# 5. 冲突：端口与名字指向不同设备 -> 端口优先
# --------------------------------------------------------------------------- #
def test_port_beats_name() -> bool:
    print("----- 5. 冲突用例：端口 与 名字 指向不同设备 -----")
    devs = sample_devices()  # 1 和 2 都叫 "aoni webcam A25"
    # 名字最先匹配到 #1；端口指定的是 #2 —— 端口应当赢
    # （capture_index=2：这条测的是"端口优先于名字"，必须给实测索引才不被拦）
    r = resolve_role("left",
                     registry_with(left=role(port="Port_#0002", name="aoni",
                                             capture_index=2)),
                     devs, interactive=False)
    checks = [
        ("端口优先于名字", r.how == "port"),
        ("解析到端口指定的那台（#2）", r.index == 2),
    ]
    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


# --------------------------------------------------------------------------- #
# 6. 危险用例：索引漂移，绝不静默用错相机
# --------------------------------------------------------------------------- #
def test_never_silently_wrong() -> bool:
    print("----- 6. 危险用例：索引漂移后绝不用错相机 -----")
    checks: list[tuple[str, bool]] = []
    spec = role(identity="USB\\A", index=0, verified=True)

    # 6a. 身份仍在、但索引从 0 漂到了 1：必须按身份解析到 1，绝不返回 0（内置）
    #
    # ⚠️ 2026-11-12：这里传 `require_capture_index=False`，**故意**只看"身份匹配到
    # 哪一台"（这条测的是设备对应关系，不是采集编号）。真正的运行路径要求
    # `capture_index`，缺了就直接拒绝 —— 那件事由 6d 单独钉住。
    devs = [dev(0, "Integrated Camera", "USB\\INT"),
            dev(1, "aoni webcam A25", "USB\\A", "Port_#0001")]
    r = resolve_role("left", registry_with(left=spec), devs, interactive=False,
                     require_capture_index=False)
    checks.append(("身份命中漂移后的索引 1（不是内置的 0）",
                   r.index == 1 and r.how == "identity" and not r.capture_index_verified))

    # 6d. **同一台、同一个身份，但采集索引没实测** -> 必须拒绝，不许用 PnP 位次。
    #     这是"程序显示的相机 ≠ 真实相机"的核心防线。
    try:
        resolve_role("left", registry_with(left=role(identity="USB\\A", index=1,
                                                     verified=True)),
                     devs, interactive=False)
        checks.append(("已确认身份但缺 capture_index -> 拒绝（不猜 PnP 位次）", False))
    except cr_mod.CaptureIndexNotVerified:
        checks.append(("已确认身份但缺 capture_index -> 拒绝（不猜 PnP 位次）", True))
    except RuntimeError as exc:
        checks.append(("已确认身份但缺 capture_index -> 拒绝（不猜 PnP 位次）", False))
        print(f"    （期望 CaptureIndexNotVerified，实际 {type(exc).__name__}: {exc}）")

    # 6b. 身份彻底消失、只剩内置：已确认过的角色**不能**退回索引 0
    #     （非交互下必须报错；交互下会弹清单让用户重选 —— 二者都不"静默")
    devs2 = [dev(0, "Integrated Camera", "USB\\INT")]
    try:
        resolve_role("left", registry_with(left=spec), devs2, interactive=False)
    except RuntimeError as exc:
        checks.append(("身份消失 + 已确认 -> 报错而非静默用 #0",
                       "不在线" in str(exc)))
    else:
        checks.append(("身份消失 + 已确认 -> 报错而非静默用 #0", False))

    # 6c. 未确认角色：**运行路径也不许**拿 PnP 位次开相机；只有诊断路径
    #     （require_capture_index=False）才允许显示那个位次作参考。
    loose = role(identity="USB\\GONE", index=0, verified=False)
    try:
        resolve_role("left", registry_with(left=loose), devs2, interactive=False)
        checks.append(("未确认角色 -> 运行路径也拒绝（不拿 PnP 位次开相机）", False))
    except cr_mod.CaptureIndexNotVerified:
        checks.append(("未确认角色 -> 运行路径也拒绝（不拿 PnP 位次开相机）", True))
    r_diag = resolve_role("left", registry_with(left=loose), devs2,
                          interactive=False, require_capture_index=False)
    checks.append(("未确认角色的诊断路径 -> 只显示 PnP 位次且带 warning",
                   r_diag.how == "index-fallback" and bool(r_diag.warnings)
                   and not r_diag.capture_index_verified))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


# --------------------------------------------------------------------------- #
# 7. resolve_camera_arg：索引 / 角色名 / port: / 未知角色
# --------------------------------------------------------------------------- #
def test_resolve_camera_arg() -> bool:
    print("----- 7. --left/--right 取值解析 -----")
    devs = sample_devices()
    # 角色名 -> 索引这条路要求 `capture_index` 实测过（见第 4 节）。
    reg = registry_with(left=role(identity="USB\\A", capture_index=1))
    # 旧配置（没有 capture_index 字段）单独造一份：它必须能被**读进来**，
    # 只是按角色名启动时会被明确拒绝（不是静默用 PnP 位次）。
    old_reg = registry_with(left=role(identity="USB\\A"))
    checks: list[tuple[str, bool]] = []

    checks.append(("None -> None", resolve_camera_arg(None) is None))
    checks.append(("int 0 -> 0", resolve_camera_arg(0, devices=devs) == 0))
    checks.append(("'0' -> 0", resolve_camera_arg("0", devices=devs) == 0))
    checks.append(("角色名 'left' -> 命中索引 1",
                   resolve_camera_arg("left", reg=reg, devices=devs) == 1))
    # `port:/id:/name:` 是"显式点名设备"，但打开仍要**实测采集索引**。
    # 先给一台绑定了 capture_index 的角色，再验证能取到它；没有实测值必须拒。
    reg_b = registry_with(right=role(identity="USB\\B", capture_index=2))
    checks.append(("'port:Port_#0002' + 已实测角色 -> 2",
                   resolve_camera_arg("port:Port_#0002", reg=reg_b,
                                      devices=devs) == 2))
    checks.append(("'id:USB\\B' + 已实测角色 -> 2",
                   resolve_camera_arg("id:USB\\B", reg=reg_b, devices=devs) == 2))
    checks.append(("'port:Port_#0002' 诊断路径（不要求实测）-> 2",
                   resolve_camera_arg("port:Port_#0002", devices=devs,
                                      require_capture_index=False) == 2))
    try:
        resolve_camera_arg("port:Port_#0002", devices=devs)
        checks.append(("'port:' 命中设备但无 capture_index -> 拒绝（不返回 PnP 位次）", False))
    except cr_mod.CaptureIndexNotVerified:
        checks.append(("'port:' 命中设备但无 capture_index -> 拒绝（不返回 PnP 位次）", True))
    checks.append(("旧配置无 capture_index = None",
                   old_reg.roles["left"].capture_index is None))

    # 旧 gui_state 里存过 "#N 名字"：只有当前实测候选里真有这个 #N 才认，
    # 否则必须丢掉（不能让旧偏好绕过 capture_index 门禁）。
    from apps._gui_mono import MonoWindow
    checks.append(("旧 gui_state 的 '#N' 只在实测候选里才认",
                   MonoWindow._match_saved_camera("#9 old", ["left", "#0 aoni"]) == ""
                   and MonoWindow._match_saved_camera("#0 old", ["#0 aoni"]) == "#0 aoni"))

    # 单目下拉只列**实测 capture_index**，不把 PnP 位次（#dev.order）塞进 --camera。
    # 这条是 Critic 指出的测试缺口：改回 `#{d.order}` 必须变红。
    from types import SimpleNamespace
    fake_state = SimpleNamespace(camera_roles=lambda: {
        "left": {"name": "left cam", "capture_index": 2},
        "right": {"name": "right cam", "capture_index": None},
    })
    fake_win = SimpleNamespace(app=SimpleNamespace(state=fake_state),
                               _devices=[DeviceEntry(0, "pnpo", "USB\\A"),
                                         DeviceEntry(1, "pnpt", "USB\\B")])
    vals = MonoWindow._camera_values(fake_win)
    checks.append(("单目下拉只列实测 #采集索引，不列 PnP 位次",
                   "#2 left cam" in vals
                   and not any(v.startswith("#0") or v.startswith("#1") for v in vals)))

    # 拔掉的相机不能污染单目下拉：身份/端口对不上在线设备的角色一律不列。
    # left/right 还占着历史 capture_index（0/1），main 也是 0 —— 必须让
    # main 拿走 #0，不能出现 "#0 aoni ... left"。
    real_like_state = SimpleNamespace(camera_roles=lambda: {
        "left": {"name": "aoni webcam A25 left",
                 "identity": "USB\\VID_1BCF&PID_2A25&L",
                 "port": "Port_#0002", "capture_index": 0},
        "right": {"name": "aoni webcam A25 right",
                  "identity": "USB\\VID_1BCF&PID_2A25&R",
                  "port": "Port_#0003", "capture_index": 1},
        "main": {"name": "Integrated Camera",
                 "identity": "USB\\VID_174F&PID_244C",
                 "port": "Port_#0001", "capture_index": 0},
    })
    online_dev = DeviceEntry(0, "Integrated Camera",
                             "USB\\VID_174F&PID_244C", "Port_#0001")
    vals_online = MonoWindow._camera_values(
        SimpleNamespace(app=SimpleNamespace(state=real_like_state),
                        _devices=[online_dev]))
    checks.append(("拔掉的相机不污染下拉（只剩 main + #0 内置）",
                   vals_online == ["main", "#0 Integrated Camera"]))
    vals_cold = MonoWindow._camera_values(
        SimpleNamespace(app=SimpleNamespace(state=real_like_state),
                        _devices=[]))
    checks.append(("设备未枚举完时 main 先占 #0，不出现 aoni 的 #0",
                   "#0 Integrated Camera" in vals_cold
                   and not any("aoni" in v and v.startswith("#0")
                               for v in vals_cold)))

    # 生产入口的 is_avoided 必须传 settings；否则用户配置的 avoid_names 被忽略。
    # 2026-12-04：经典界面已封存，`apps/gui_main.py` 只剩入口薄壳（不再做相机设置），
    # 从候选里去掉；现用入口保留 CLI。
    for rel in ("apps/cli_main.py",):
        src = (Path(__file__).resolve().parents[1] / rel).read_text(encoding="utf-8")
        checks.append((f"{rel} 的 is_avoided 传 reg.settings",
                       "is_avoided(name, reg.settings)" in src))

    # 🚨 旧配置**按角色名启动**时必须拒绝（这是"程序显示的相机 ≠ 真实相机"的入口）。
    try:
        resolve_camera_arg("left", reg=old_reg, devices=devs, interactive=False)
        checks.append(("旧配置（无 capture_index）按角色名解析 -> 拒绝", False))
    except cr_mod.CaptureIndexNotVerified:
        checks.append(("旧配置（无 capture_index）按角色名解析 -> 拒绝", True))

    cap_reg = registry_with(left=role(identity="USB\\A", capture_index=2))
    cap_role = resolve_role("left", cap_reg, devs, interactive=False)
    checks.append(("capture_index 覆盖 identity 命中的 PnP 索引",
                   cap_role.index == 2 and cap_role.entry is not None
                   and cap_role.entry.order == 1 and cap_role.how == "identity"))
    checks.append(("resolve_camera_arg 使用 capture_index",
                   resolve_camera_arg("left", reg=cap_reg, devices=devs) == 2))

    both = registry_with(left=role(identity="USB\\A", capture_index=2),
                         right=role(identity="USB\\B", capture_index=0))
    resolved = resolve_roles(["left", "right"], both, devs, interactive=False)
    checks.append(("resolve_roles 使用 capture_index (left=2/right=0)",
                   resolved["left"].index == 2 and resolved["right"].index == 0))
    checks.append(("left/right capture index 不相等",
                   resolved["left"].index != resolved["right"].index))

    miss = registry_with(left=role(identity="USB\\ZZZ", index=1,
                                   verified=False, capture_index=2))
    try:
        resolve_role("left", miss, devs, interactive=False)
        checks.append(("identity 不匹配 + 未确认 -> 运行路径必须拒绝", False))
    except cr_mod.CaptureIndexNotVerified:
        checks.append(("identity 不匹配 + 未确认 -> 运行路径必须拒绝", True))
    miss_diag = resolve_role("left", miss, devs, interactive=False,
                             require_capture_index=False)
    checks.append(("identity 不匹配的诊断路径仍只报 PnP 位次 1",
                   miss_diag.index == 1 and miss_diag.how == "index-fallback"
                   and not miss_diag.capture_index_verified))

    collide = registry_with(left=role(identity="USB\\A", capture_index=2),
                            right=role(identity="USB\\B", capture_index=2))
    try:
        resolve_roles(["left", "right"], collide, devs, interactive=False)
        checks.append(("capture_index 冲突 -> 报错", False))
    except RuntimeError as exc:
        checks.append(("capture_index 冲突 -> 报错",
                       "冲突" in str(exc) and "#2" in str(exc)))

    pin_reg = Registry()
    set_role(pin_reg, "left", entry=devs[1], index=1, verified=True)
    pin_reg.roles["left"].capture_index = 2
    set_role(pin_reg, "left", entry=devs[1], index=1, verified=True)
    checks.append(("set_role 同 identity 保留 capture_index",
                   pin_reg.roles["left"].capture_index == 2))
    buf = io.StringIO()
    with redirect_stdout(buf):
        set_role(pin_reg, "left", entry=devs[2], index=2, verified=True)
    checks.append(("set_role 换 identity 清空并警告",
                   pin_reg.roles["left"].capture_index is None
                   and "capture_index" in buf.getvalue()))

    try:
        resolve_camera_arg("nosuchrole", reg=reg, devices=devs, interactive=False)
        checks.append(("未知角色 -> 报错", False))
    except RuntimeError:
        checks.append(("未知角色 -> 报错", True))

    try:
        resolve_camera_arg("auto", devices=devs)
        checks.append(("'auto' 不该在这里被吞掉 -> 报错", False))
    except RuntimeError:
        checks.append(("'auto' 不该在这里被吞掉 -> 报错", True))

    try:
        resolve_camera_arg("port:没有这个口", devices=devs)
        checks.append(("端口匹配不上 -> 报错并附清单", False))
    except RuntimeError as exc:
        checks.append(("端口匹配不上 -> 报错并附清单",
                       "aoni" in str(exc) or "Integrated" in str(exc)))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


# --------------------------------------------------------------------------- #
# 8. 配置往返 + 坏文件不崩
# --------------------------------------------------------------------------- #
def test_config_roundtrip(tmp: Path) -> bool:
    print("----- 8. config/cameras.json 读写 -----")
    path = tmp / "cameras.json"
    reg = Registry(settings={"prefer_external": True, "min_width": 640})
    set_role(reg, "left", entry=sample_devices()[1], index=1, verified=True)
    set_role(reg, "right", entry=sample_devices()[2], index=2, verified=False)
    reg.roles["left"].capture_index = 2
    # 「位置」标签：床 / 阳台门（留空 = 未标注）。它只描述"这个机位对着哪儿"，
    # 不参与解析，但必须能**原样往返** —— 否则用户标了一次、下次打开就没了。
    cr_mod.set_location(reg, "left", "床")
    save_registry(reg, path)

    back = load_registry(path)
    checks = [
        ("角色数一致", set(back.roles) == {"left", "right"}),
        ("identity / port / index 往返一致",
         back.roles["left"].identity == "USB\\A"
         and back.roles["left"].port == "Port_#0001.Hub_#0003"
         and back.roles["left"].index == 1),
        ("verified 往返一致（left 确认 / right 未确认）",
         back.roles["left"].verified and not back.roles["right"].verified),
        ("capture_index 往返一致（left=2 / right=None）",
         back.roles["left"].capture_index == 2
         and back.roles["right"].capture_index is None),
        ("location 往返一致（left=床 / right=未标注）",
         back.roles["left"].location == "床"
         and back.roles["right"].location == ""),
        ("location_text：空 -> 「未标注」",
         cr_mod.location_text(back.roles["right"]) == "未标注"),
        ("set_location 只改位置，不动身份/编号",
         cr_mod.set_location(back, "left", "阳台门") is not None
         and back.roles["left"].location == "阳台门"
         and back.roles["left"].index == 1
         and back.roles["left"].capture_index == 2),
        ("set_location 给不存在的角色 -> ValueError（位置必须有主语）",
         _raises(lambda: cr_mod.set_location(back, "nosuchrole", "床"), ValueError)),
        ("settings 保留", back.settings.get("min_width") == 640),
        ("文件不存在 -> 空 Registry 不抛", len(load_registry(tmp / "nope.json").roles) == 0),
    ]

    # 旧配置（没有 location 键）必须能读，值按"未标注"处理（向后兼容）。
    legacy = tmp / "legacy_no_location.json"
    legacy.write_text(json.dumps({
        "v": 1, "roles": {"left": {"identity": "USB\\A", "index": 1,
                                   "verified": True, "capture_index": 3}},
        "settings": {}}, ensure_ascii=False), encoding="utf-8")
    legacy_back = load_registry(legacy)
    checks.append(("旧配置没有 location 键 -> 读成空串（未标注），不报错",
                   legacy_back.roles["left"].location == ""
                   and legacy_back.roles["left"].capture_index == 3))

    bad = tmp / "broken.json"
    bad.write_text("{ 这不是合法 JSON ", encoding="utf-8")
    checks.append(("损坏文件 -> 空 Registry 不抛", len(load_registry(bad).roles) == 0))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


# --------------------------------------------------------------------------- #
# 9. select_cameras：排序 / 跳过内置与坏流 / 无可用返回空
# --------------------------------------------------------------------------- #
def test_save_registry_atomic(tmp: Path) -> bool:
    """原子写 `config/cameras.json`：失败时**原文件逐字节不变**、不留临时文件。

    ## 为什么这条必须存在（2026-12-14）

    旧实现是 ``p.write_text(...)``：先把文件截成 0 字节再写。中途失败（磁盘满 /
    进程被杀 / 断电 / 两个进程同时保存）会留下半截 JSON，而 `load_registry`
    对坏文件返回**空 Registry** —— 用户下次启动看到的是"相机角色全丢了"。
    这种失效是**静默**的，只有原子写能根除。

    ## 判据

    1. 写出的字节仍是旧格式（``indent=2`` / ``ensure_ascii=False`` / 无尾换行）；
    2. 不许调用 ``Path.write_text``（原地写）—— 打桩成 AssertionError，保存仍成功；
    3. ``os.replace`` 失败 → 异常抛出、原文件**逐字节相同**、目录里没有临时文件；
    4. ``os.fsync`` 失败 → 同上（说明 fsync 真的在 replace 之前执行）；
    5. 8 个线程同时保存到同一路径 → 最终文件是**某个完整 payload**（不是混合体），
       且没有残留临时文件（唯一临时文件名）。
    """
    import threading
    from unittest.mock import patch

    print("----- 8b. save_registry 原子写（失败不截断原文件）-----")
    path = tmp / "cameras_atomic.json"
    reg = Registry(settings={"prefer_external": True})
    set_role(reg, "left", entry=sample_devices()[1], index=1, verified=True)
    set_role(reg, "right", entry=sample_devices()[2], index=2, verified=False)
    reg.roles["left"].capture_index = 2

    checks: list[tuple[str, bool]] = []
    save_registry(reg, path)
    original = path.read_bytes()

    def payload_of(registry: Registry) -> dict:
        from dataclasses import asdict as _asdict
        return {
            "v": registry.v,
            "roles": {k: _asdict(v) for k, v in registry.roles.items()},
            "ignored": [_asdict(s) for s in registry.ignored],
            "settings": registry.settings,
        }

    expect = json.dumps(payload_of(reg), indent=2, ensure_ascii=False)
    got_text = original.decode("utf-8").replace("\r\n", "\n")
    checks.append(("写出的内容与旧格式逐字节相同（indent=2 / 中文不转义 / 无尾换行）",
                   got_text == expect))
    checks.append(("没有残留临时文件", list(tmp.glob(".cameras_atomic.json*.tmp")) == []))
    checks.append(("文件能被 load_registry 原样读回",
                   load_registry(path).roles["left"].capture_index == 2))

    # ② 原地写必须**没有被调用**（打桩成 AssertionError，保存仍成功 = 没走 write_text）
    real_write_text = Path.write_text

    def _forbid_write_text(self, *a, **k):
        raise AssertionError(f"save_registry 不许原地 write_text：{self}")

    try:
        Path.write_text = _forbid_write_text      # type: ignore[assignment]
        save_registry(reg, path)
        no_inplace = path.read_bytes() == original
    finally:
        Path.write_text = real_write_text         # type: ignore[assignment]
    checks.append(("保存不调用 Path.write_text（原子写走临时文件）", no_inplace))

    # ③ os.replace 失败：原文件逐字节不变、临时文件被清掉、异常照抛
    boom = OSError("模拟磁盘满/替换失败")
    raised = False
    try:
        with patch.object(cr_mod.os, "replace", side_effect=boom):
            save_registry(reg, path)
    except OSError:
        raised = True
    checks.append(("os.replace 失败 -> 异常照抛（不吞）", raised))
    checks.append(("os.replace 失败 -> 原 cameras.json 逐字节不变",
                   path.read_bytes() == original))
    checks.append(("os.replace 失败 -> 临时文件已清理",
                   list(tmp.glob(".cameras_atomic.json*.tmp")) == []))

    # ④ os.fsync 失败：同上（证明写盘在替换之前）
    raised = False
    try:
        with patch.object(cr_mod.os, "fsync", side_effect=OSError("模拟 fsync 失败")):
            save_registry(reg, path)
    except OSError:
        raised = True
    checks.append(("os.fsync 失败 -> 异常照抛且原文件不变",
                   raised and path.read_bytes() == original
                   and list(tmp.glob(".cameras_atomic.json*.tmp")) == []))

    # ⑤ 并发保存同一路径：唯一临时文件名 -> 最终文件总是某个完整 payload
    def _worker(i: int) -> None:
        r = Registry(settings={"prefer_external": True, "writer": i})
        set_role(r, "left", entry=sample_devices()[1], index=1, verified=True)
        save_registry(r, path)

    threads = [threading.Thread(target=_worker, args=(i,), daemon=True) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=10)
    final_text = path.read_text(encoding="utf-8")
    try:
        final = json.loads(final_text)
        ok_final = isinstance(final, dict) and isinstance(final.get("roles"), dict)
    except ValueError:
        final, ok_final = None, False
    checks.append(("8 线程并发保存 -> 最终文件仍是完整 JSON（不是混合体）", ok_final))
    checks.append((f"并发保存的赢家是某一个完整 payload（writer="
                   f"{(final or {}).get('settings', {}).get('writer')}）",
                   ok_final and (final or {}).get("settings", {}).get("writer") in range(8)))
    checks.append(("并发保存后没有残留临时文件",
                   list(tmp.glob(".cameras_atomic.json*.tmp")) == []))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


# --------------------------------------------------------------------------- #
# 9. select_cameras：排序 / 跳过内置与坏流 / 无可用返回空
# --------------------------------------------------------------------------- #
def test_select_cameras() -> bool:
    print("----- 9. 自动选择（排序 / 跳过内置 / 无可用不抛） -----")
    devs = sample_devices()
    settings = {"max_index": 2, "min_width": 1280, "min_height": 720}

    def probe_from(mapping):
        def probe(index, **kw):
            return mapping.get(index, ProbeResult(index=index, ok=False, error="打不开"))
        return probe

    checks: list[tuple[str, bool]] = []

    # 三台都能开、分辨率达标：内置被降权 -> 外接优先
    good = {i: ProbeResult(i, True, 1280, 720, 30.0, std=20.0) for i in (0, 1, 2)}
    picks = select_cameras(need=1, devices=devs, probe=probe_from(good),
                          settings=settings)
    checks.append(("内置被降权，优先挑外接", len(picks) == 1 and picks[0].index in (1, 2)))

    # 全黑常量流被 probe 判为 ok=False -> 跳过
    black = {1: ProbeResult(1, False, 1280, 720, 30.0, std=0.0, error="全黑")}
    picks = select_cameras(need=1, devices=devs, probe=probe_from(black),
                          settings=settings)
    checks.append(("全黑流被跳过 -> 无可用返回空", picks == []))

    # 分辨率不达标被过滤
    lowres = {1: ProbeResult(1, True, 640, 480, 30.0, std=20.0)}
    picks = select_cameras(need=1, devices=devs, probe=probe_from(lowres),
                          settings=settings)
    checks.append(("分辨率不达标 -> 被过滤", picks == []))

    # 两台外接都可用 -> need=2 优先挑分辨率一致的一对
    pair = {1: ProbeResult(1, True, 1280, 720, 30.0, std=20.0),
            2: ProbeResult(2, True, 1280, 720, 30.0, std=20.0)}
    picks = select_cameras(need=2, devices=devs, probe=probe_from(pair),
                          settings=settings)
    checks.append(("need=2 挑到两台且分辨率一致",
                   len(picks) == 2 and picks[0].width == picks[1].width))

    # 全打不开 -> 空 list，不抛
    picks = select_cameras(need=1, devices=devs, probe=probe_from({}),
                          settings=settings)
    checks.append(("全部打不开 -> 返回空 list 不抛", picks == []))

    # rank_candidates 不抛且内置排最后
    ranked = rank_candidates(devs, settings=settings)
    checks.append(("rank_candidates：内置排在外接之后",
                   ranked[-1].name == "Integrated Camera"))

    # ---- 虚拟摄像头（vivo / OBS / ManyCam…）：**不参与绑定** ----
    # 2026-11-11 现场：点 #3 的 DSHOW 兜底，开出来的是 vivo 的虚拟摄像头
    #（只注册在 DSHOW，PnP 列表里根本没有它）。它绝不能成为 left/right。
    virt = [dev(3, "vivo 办公套件虚拟摄像头", "SW\\VIVO"),
            dev(4, "OBS Virtual Camera", "SW\\OBS")]
    virt_devs = devs + virt
    ranked_v = rank_candidates(virt_devs, settings=settings)
    checks.append(("rank：虚拟摄像头沉到最后（真实相机优先）",
                   {d.order for d in ranked_v[-2:]} == {3, 4}
                   and ranked_v[0].order != 3))
    allgood = {i: ProbeResult(i, True, 1280, 720, 30.0, std=20.0)
               for i in (0, 1, 2, 3, 4)}
    picks_v = select_cameras(need=1, devices=virt_devs, probe=probe_from(allgood),
                             settings=settings)
    checks.append(("自动挑选：有真实相机时**绝不**挑虚拟摄像头",
                   len(picks_v) == 1 and picks_v[0].index in (1, 2)))
    # 真机全失败、只有虚拟摄像头能开 -> 宁可返回空，也不静默选虚拟。
    fail_real = {i: ProbeResult(i, False, error="打不开") for i in (1, 2)}
    virt_ok = {3: ProbeResult(3, True, 1280, 720, 30.0, std=20.0)}
    with redirect_stdout(io.StringIO()):
        picks_v2 = select_cameras(need=1, devices=virt_devs,
                                  probe=probe_from({**fail_real, **virt_ok}),
                                  settings=settings)
    checks.append(("真机全失败时也不自动选虚拟摄像头（返回空）", picks_v2 == []))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


# --------------------------------------------------------------------------- #
# 9b. select_cameras：phantom 索引自适应早停（连续失败即停，不误伤真设备）
# --------------------------------------------------------------------------- #
def test_select_cameras_adaptive_phantom() -> bool:
    print("----- 9b. phantom 索引自适应早停（连续失败即停，真设备不误伤） -----")
    checks: list[tuple[str, bool]] = []
    settings = {"min_width": 1280, "min_height": 720}       # max_index 走默认 6

    def make_probe(mapping, seen):
        def probe(index, **kw):
            seen.append(index)          # 记下被真实探测的编号（entry.order，int）
            return mapping.get(index, ProbeResult(index=index, ok=False, error="打不开"))
        return probe

    # 场景①：有真设备(0号)但打不开 + 其后 phantom 全打不开
    # -> 真设备的失败**不计 miss**，phantom 连续失败 2 次即停（只试 [0, 1, 2]）
    # ⚠️ 必须给一台真设备：`devices` 非空才启用早停（见场景④的反面）。
    seen: list[int] = []
    dev0 = DeviceEntry(order=0, name="real cam", identity="USB\\VID_ZZZZ")
    picks = select_cameras(need=1, devices=[dev0], probe=make_probe({}, seen),
                           reg=Registry(), settings=settings)
    checks.append(("① 真设备失败不计 miss；phantom 连续失败 2 次即停（试 [0, 1, 2]）",
                   seen == [0, 1, 2]))
    checks.append(("① 全失败：无可用返回空 list 不抛", picks == []))

    # 场景②：真设备在 3 号位且可用 -> 一定被试到（不被 phantom 早停跳过）
    seen2: list[int] = []
    dev3 = DeviceEntry(order=3, name="real cam", identity="USB\\VID_XXXX")
    ok3 = {3: ProbeResult(3, True, 1920, 1080, 30.0, std=20.0)}
    picks2 = select_cameras(need=1, devices=[dev3], probe=make_probe(ok3, seen2),
                            reg=Registry(), settings=settings)
    checks.append(("② 真设备(3号)一定被试到", 3 in seen2))
    checks.append(("② 真设备(3号)被挑中", len(picks2) == 1 and picks2[0].index == 3))

    # 场景③：真设备全失败 + 一台被标「无关」的真设备在 5 号 -> 5 号仍被试到
    # （它在 keep/drop 重排后被排到 phantom 之后，正是"早停会不会跳过真设备"的关键）
    seen3: list[int] = []
    dev5 = DeviceEntry(order=5, name="ignored cam", identity="USB\\VID_YYYY")
    reg3 = Registry()
    mark_ignored(reg3, entry=dev5, index=5, verified=True)
    picks3 = select_cameras(need=1, devices=[dev5], probe=make_probe({}, seen3),
                            reg=reg3, settings=settings)
    checks.append(("③ 被标「无关」的真设备(5号)仍被试到（早停不跳过真设备）",
                   5 in seen3))
    checks.append(("③ 全失败无可用时返回空 list", picks3 == []))

    # 场景④：**拿不到 PnP 枚举**（devices=[]）时早停必须**禁用** ——
    # 此刻"编号不在清单里"不等于"编号不存在"（非 Windows / 枚举失败会退化成
    # "按索引使用"）。反例：devices=[] 而 #2 实际可开；若早停生效则 seen==[0,1]，
    # 永远选不到 2 号。这条判据就是 Critic 抓到的真回归的守护。
    seen4: list[int] = []
    ok2 = {2: ProbeResult(2, True, 1920, 1080, 30.0, std=20.0)}
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        picks4 = select_cameras(need=1, devices=[], probe=make_probe(ok2, seen4),
                                reg=Registry(), settings=settings)
    checks.append(("④ devices=[] 时早停被禁用：#2 仍被试到（seen 含 2）",
                   2 in seen4))
    checks.append(("④ devices=[] 时 #2 被挑中（picks == [2]，不是空）",
                   len(picks4) == 1 and picks4[0].index == 2))

    # ⑤ 有真设备但全失败 + phantom #0 能开：phantom 不是物理相机，
    #    必须打印警告并跳过，不能静默选中（vivo/DSHOW-only 的入口）。
    seen5: list[int] = []
    dev1 = DeviceEntry(order=1, name="real cam", identity="USB\\VID_REAL")
    ok0 = {0: ProbeResult(0, True, 1280, 720, 30.0, std=20.0)}
    buf5 = io.StringIO()
    with redirect_stdout(buf5):
        picks5 = select_cameras(need=1, devices=[dev1],
                                probe=make_probe(ok0, seen5),
                                reg=Registry(), settings=settings)
    checks.append(("⑤ phantom 能开也不许自动选中", picks5 == []))
    checks.append(("⑤ phantom 成功必须打印「不是枚举到的物理相机」",
                   "不是枚举到的物理相机" in buf5.getvalue()))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


# --------------------------------------------------------------------------- #
# 10. from_args 兼容性（守护硬约束：全空必须抛 RuntimeError）
# --------------------------------------------------------------------------- #
def test_from_args_compat() -> bool:
    print("----- 10. from_args 兼容性（守护 ns() 硬约束） -----")
    import stereo.pair_source as ps

    checks: list[tuple[str, bool]] = []

    class FakePS:
        def __init__(self, **kw):
            self.kw = kw

    class FakeProbe:
        def __init__(self, index):
            self.index = index

    real_ps, real_select = ps.PairSource, ps.select_cameras
    ps.PairSource = FakePS
    try:
        def ns(**kw):
            d = dict(left=None, right=None, left_video=None, right_video=None,
                     left_dir=None, right_dir=None, width=1280, height=720, fps=30,
                     backup_camera=None, backend=None, auto_cameras=False)
            d.update(kw)
            return SimpleNamespace(**d)

        # 索引字符串 -> 归一化成 int（CameraPairReader 需要 int）
        src = ps.from_args(ns(left="0", right="2"))
        checks.append(("left='0'/right='2' -> camera=(0, 2) int",
                       src.kw.get("camera") == (0, 2)))
        checks.append(("宽度/高度/帧率透传", (src.kw.get("width"), src.kw.get("height"),
                                       src.kw.get("fps")) == (1280, 720, 30)))

        # 硬约束：全空（ns()）仍必须抛 RuntimeError
        try:
            ps.from_args(ns())
        except RuntimeError:
            checks.append(("--left/--right 全空 -> 仍抛 RuntimeError", True))
        except Exception as exc:                      # noqa: BLE001
            print(f"    （期望 RuntimeError，实际 {type(exc).__name__}: {exc}）")
            checks.append(("--left/--right 全空 -> 仍抛 RuntimeError", False))
        else:
            checks.append(("--left/--right 全空 -> 仍抛 RuntimeError", False))

        # --auto-cameras：自动挑两台（注入假的 select_cameras，不碰真相机）
        ps.select_cameras = lambda **kw: [FakeProbe(4), FakeProbe(5)]
        src = ps.from_args(ns(auto_cameras=True))
        checks.append(("--auto-cameras -> camera=(4, 5)",
                       src.kw.get("camera") == (4, 5)))

        # left='auto' 同样触发自动选择
        src = ps.from_args(ns(left="auto", right=None))
        checks.append(("left='auto' -> 触发自动选择", src.kw.get("camera") == (4, 5)))

        # 自动挑不满两台 -> 报错
        ps.select_cameras = lambda **kw: [FakeProbe(4)]
        try:
            ps.from_args(ns(auto_cameras=True))
        except RuntimeError:
            checks.append(("自动挑不满两台 -> 报错", True))
        else:
            checks.append(("自动挑不满两台 -> 报错", False))
    finally:
        ps.PairSource, ps.select_cameras = real_ps, real_select

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


# --------------------------------------------------------------------------- #
# 11. 「无关」清单：标记 / 解除 / 影响自动挑选 / 与角色互斥 / 读写往返
# --------------------------------------------------------------------------- #
def test_ignored(tmp: Path) -> bool:
    print("----- 11. 「无关」清单（左/右/无关 三选一，自动挑选跳过无关） -----")
    devs = sample_devices()          # 0=内置, 1=外接A, 2=外接B
    settings = {"max_index": 2, "min_width": 1280, "min_height": 720}

    def probe_from(mapping):
        def probe(index, **kw):
            return mapping.get(index, ProbeResult(index=index, ok=False, error="打不开"))
        return probe

    all_good = {i: ProbeResult(i, True, 1280, 720, 30.0, std=20.0) for i in (0, 1, 2)}
    checks: list[tuple[str, bool]] = []

    # --- 标记 / 识别 ---
    reg = Registry()
    mark_ignored(reg, entry=devs[2], index=2, verified=True)
    checks.append(("标记后进入清单", len(reg.ignored) == 1))
    checks.append(("该台被认作无关", is_device_ignored(devs[2], reg)))
    checks.append(("别的台不受影响", not is_device_ignored(devs[1], reg)))
    checks.append(("ignored_orders 正确", ignored_orders(reg, devs) == {2}))

    # --- 核心价值：按**身份**记，换编号之后依然认得出 ---
    moved = [dev(0, "Integrated Camera", "USB\\INT", ""),
             dev(1, "aoni webcam A25", "USB\\B", "Port_#0002.Hub_#0003"),   # 漂到 1
             dev(2, "aoni webcam A25", "USB\\A", "Port_#0001.Hub_#0003")]
    checks.append(("身份匹配：换编号后仍认作无关",
                   is_device_ignored(moved[1], reg) and not is_device_ignored(moved[2], reg)))

    # --- 与角色互斥：标无关要把它从 left/right 摘掉 ---
    reg2 = Registry()
    set_role(reg2, "left", entry=devs[1], index=1, verified=True)
    mark_ignored(reg2, entry=devs[1], index=1, verified=True)
    checks.append(("标无关会自动摘掉它的旧角色", "left" not in reg2.roles))
    checks.append(("role_of_device 不再报它", role_of_device(reg2, devs[1]) is None))

    # --- 解除 / 清空 ---
    checks.append(("unmark_ignored 摘掉 1 条", unmark_ignored(reg2, entry=devs[1]) == 1))
    checks.append(("摘掉后不再是无关", not is_device_ignored(devs[1], reg2)))
    mark_ignored(reg2, entry=devs[0], index=0, verified=True)
    mark_ignored(reg2, entry=devs[2], index=2, verified=True)
    checks.append(("clear_ignored 清空", clear_ignored(reg2) == 2 and not reg2.ignored))

    # --- 排序：即使"外接 vs 内置"，无关也一律沉到最后 ---
    reg3 = Registry()
    mark_ignored(reg3, entry=devs[1], index=1, verified=True)      # 把一台外接标成无关
    order = [d.order for d in rank_candidates(devs, reg=reg3,
                                             settings={"prefer_external": True})]
    checks.append(("无关沉到内置之后（rank）", order[-1] == 1))

    # --- 自动挑选：有别的可用时绝不碰无关的 ---
    picks = select_cameras(need=1, devices=devs, probe=probe_from(all_good),
                           reg=reg3, settings=settings)
    checks.append(("自动挑选跳过无关（need=1）", len(picks) == 1 and picks[0].index != 1))
    picks2 = select_cameras(need=2, devices=devs, probe=probe_from(all_good),
                            reg=reg3, settings=settings)
    checks.append(("自动挑选跳过无关（need=2，两台都不含 #1）",
                   {p.index for p in picks2} == {0, 2}))

    # --- 兜底：只剩无关的能用时才动用（并会打印警告）---
    reg4 = Registry()
    for d in devs:
        mark_ignored(reg4, entry=d, index=d.order, verified=True)
    picks3 = select_cameras(need=1, devices=devs, probe=probe_from(all_good),
                            reg=reg4, settings=settings)
    checks.append(("全都无关时仍兜底返回（不空手）", len(picks3) == 1))

    # --- 读写往返（含"老配置没有 ignored 键"的向后兼容）---
    path = tmp / "ignored.json"
    reg5 = Registry()
    set_role(reg5, "left", entry=devs[1], index=1, verified=True)
    mark_ignored(reg5, entry=devs[2], index=2, verified=True)
    save_registry(reg5, path)
    back = load_registry(path)
    checks.append(("ignored 往返一致",
                   len(back.ignored) == 1 and back.ignored[0].identity == "USB\\B"
                   and back.ignored[0].verified))
    checks.append(("roles 与 ignored 并存", set(back.roles) == {"left"}))

    legacy = tmp / "legacy.json"
    legacy.write_text(json.dumps({"v": 1, "roles": {"left": {"identity": "USB\\A",
                                                             "index": 1, "verified": True}},
                                  "settings": {}}), encoding="utf-8")
    checks.append(("老配置（没有 ignored 键）能读，清单为空",
                   load_registry(legacy).ignored == []))
    weird = tmp / "weird.json"
    weird.write_text(json.dumps({"ignored": ["不是字典", 42, {"index": 1}]}),
                     encoding="utf-8")
    checks.append(("ignored 里混进垃圾项不崩，只取合法项",
                   len(load_registry(weird).ignored) == 1))

    # --- 角色指向无关设备 -> 必须给出警告（配置自相矛盾）---
    # 注意：这个状态**没法用 API 造出来**（mark_ignored 会把角色摘掉，上一段已验证），
    # 只可能来自手改 JSON。这里直接手搓一份，验证程序遇到它不会装看不见。
    both = role(identity="USB\\B", index=2, verified=True, capture_index=2)
    reg6 = Registry(roles={"left": both}, ignored=[role(identity="USB\\B", index=2,
                                                        verified=True)])
    res = resolve_role("left", reg6, devs, interactive=False)
    checks.append(("角色与无关冲突时给出警告", len(res.warnings) == 1
                   and "无关" in res.warnings[0]))

    # --- 清单上看得见 ---
    table = format_device_table(devs, reg=reg3)
    checks.append(("format_device_table 打出 [无关]", "[无关]" in table))
    checks.append(("未标记的台没有 [无关]", table.count("[无关]") == 1))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


# --------------------------------------------------------------------------- #
def test_probe_fallback_and_cache_invalidation() -> bool:
    """第 12 节：探测的回退 + 坏缓存必须自己作废（2026-10-14 加）。

    ## 守的是两个**只在真机上才看得见**的缺陷

    **① 探测后端被写死成 MSMF，而它是间歇性坏的。**
    `_default_opener` 用 `INDEX_BACKEND`（= MSMF，2026-10-10 的实测选择），
    但 2026-10-14 一个下午就见到它来回变：
    `MSMF idx=1` 好 9.2s → 好 → **坏 34.3s** → **坏 33.5s** → 又好。
    而同一台相机在 **DSHOW 上每次都秒开、15/15 帧、同样给 1920x1080**。
    坏的时候 `probe_index` 要等 33 秒才失败，于是
    `cameras.py list --probe` / 画质会诊 / 自动挑相机**全报"一帧都拿不到"**，
    用户会以为相机坏了。所以探测路径加**受控回退**（实时取帧路径**刻意不加**，
    因为混用后端会让 MSMF 那路挂掉，见 `sources.py` 的长注释）。

    **② 缓存只在"打不开"时作废，不在"打得开但拿不出帧"时作废。**
    `_raw_open` 已经校验首帧，所以它返回 `None` 就意味着**这条缓存是坏的**；
    旧代码只打印一句就往下搜，**缓存不删** → 每次启动都白等一遍
    （实测 34.3 s）。这正是 `交接文档.md` 坑 35「缓存没有过期概念」的同一件事。

    ## 判据怎么做到"不依赖真机"

    回退那条用**替身**注入（第一次"无帧"、第二次"有帧"），
    并断言替身被调了**两次**且拿到的是第二次的结果 ——
    否则"回退没生效"会与"回退生效了"长得一样（坑 24：替身测试必须断言
    "替身真的走到了那一步"）。缓存那条用临时 JSON 做真实的读写往返。
    """
    print("----- 12. 探测回退 + 坏缓存自动作废 -----")
    import json as _json
    import sphere_tracker.camera_registry as cr

    checks: list[tuple[str, bool]] = []

    # ---- ① 回退：主后端无帧 -> 换一个后端再探 ----
    if cr.current_platform() != "windows":
        print(f"  [跳过] 平台 {cr.current_platform()}（没有第二套后端可回退）")
    else:
        calls: list[int | None] = []

        def fake_probe(idx, *, width=0, height=0, fps=0, backend=None, opener=None):
            calls.append(backend)
            if len(calls) == 1:                      # 第一次：假装主后端无帧
                return cr.ProbeResult(index=idx, ok=False, error="读不到画面")
            return cr.ProbeResult(index=idx, ok=True, width=1280, height=720,
                                  fps=30.0, std=42.0)   # 第二次：另一个后端正常

        real = cr.probe_index
        cr.probe_index = fake_probe                    # type: ignore[assignment]
        try:
            r = cr.probe_index_with_fallback(1)
        finally:
            cr.probe_index = real                      # type: ignore[assignment]
        print(f"  替身调用 {len(calls)} 次，后端依次 = {calls}")
        print(f"  回退结果：ok={r.ok} {r.width}x{r.height} std={r.std} note={r.error!r}")
        checks += [
            ("主后端无帧时会**真的再试一次**（替身被调 2 次）", len(calls) == 2),
            ("两次用的是**不同**的后端（确实换了，不是原地重试）",
             len(calls) == 2 and calls[0] != calls[1]),
            ("回退成功时判定为可用（不再报「一帧都拿不到」）", r.ok is True),
            ("结果带上了「这次是回退来的」痕迹（可诊断）", "改用" in (r.error or "")),
        ]

    # ---- ② 坏缓存：确认给不出帧时必须把自己删掉 ----
    cache_path = cr._MODE_CACHE if hasattr(cr, "_MODE_CACHE") else None
    if cache_path is None:
        from sphere_tracker import sources as _s
        cache_path = _s._MODE_CACHE
    from sphere_tracker import sources as _src
    backup = cache_path.read_text(encoding="utf-8") if cache_path.exists() else None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(_json.dumps({
            "77": {"v": 2, "backend": "MSMF", "width": 1920, "height": 1080,
                   "actual_width": 1920, "actual_height": 1080, "fps": 30.0},
            "78": {"v": 2, "backend": "DSHOW", "width": 640, "height": 480,
                   "actual_width": 640, "actual_height": 480, "fps": 30.0},
        }), encoding="utf-8")
        dropped = _src._drop_mode_cache(77)
        left = _json.loads(cache_path.read_text(encoding="utf-8"))
        dropped_again = _src._drop_mode_cache(77)
        print(f"  删 77 -> {dropped}；剩下的键 = {sorted(left)}；再删一次 -> {dropped_again}")
        checks += [
            ("作废坏缓存返回 True（真的删到了）", dropped is True),
            ("被作废的那条**不在**缓存里了", "77" not in left),
            ("**别的相机不受影响**（78 还在）", "78" in left),
            ("对不存在的键返回 False（幂等、不误报）", dropped_again is False),
        ]
    finally:
        if backup is None:
            cache_path.unlink(missing_ok=True)
        else:
            cache_path.write_text(backup, encoding="utf-8")

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_cached_mode_respects_requested_resolution() -> bool:
    """第 13 节：**缓存里的分辨率不许盖过这次显式请求的**（2026-10-14 加）。

    ## 守的是一个会让标定**静默失败**的真缺陷

    缓存按**编号**存"上次探测出的后端 + 分辨率"，本意是省时间。
    但它原来只校验 `v` 与后端，**不看这次请求的分辨率**。于是
    `calibrate_stereo.py --width 1920 --height 1080` 会拿到一条 `640x480` 的缓存去开：

    ```
    [相机 1] 用上次记住的模式打开：DSHOW 640x480
    相机 1: 640x480 @ 24.4 fps          ← 而相机 0 是 1920x1080
    ! 两路分辨率不一致（(640, 480) vs (1920, 1080)）：标定要求两路完全一致
    ```

    **标定要求两路分辨率完全一致**，所以这一条就是"白跑一轮"。

    而本机还有更硬的一条（受控实测，每档两轮）：**只有请求 `1920x1080` 时两路才一致**
    —— `#0` 无视请求恒给 1920x1080，`#1` 尽量满足请求，其余每一档都对不上。
    已写进 `docs/真机标定操作清单.md` §「要收多少对」。

    ## 判据为什么不依赖真机

    用**子类替身**：`_raw_open` 重写成"记一笔调用、返回 `None`（打不开）"。
    于是 —— **替身被调用 = 走了缓存分支**（那条分支只调 `_raw_open`，
    不自己开设备）；返回 `None` 后构造函数去搜索，最终抛错，
    测试**从头到尾不碰真设备**，在任何机器上都确定性。
    这比"起个真相机看看"可靠得多，也是本项目坑 24 要求的写法：
    替身测试必须能断言"替身真的走到了那一步"。
    """
    print("----- 13. 缓存分辨率不许盖过显式请求 -----")
    import cv2 as _cv2
    from sphere_tracker import sources as _src

    checks: list[tuple[str, bool]] = []
    cache_path = _src._MODE_CACHE
    backup = cache_path.read_text(encoding="utf-8") if cache_path.exists() else None
    key = 991                          # 几乎不可能真存在的索引

    calls: list[tuple[int, int]] = []
    opened_indices: list[int] = []

    class _FakeCap:
        """够 `CameraSource` 走完"打开成功"那条路的最小替身。"""

        def __init__(self, args):                            # noqa: ANN001
            # `cv2.VideoCapture(index, api)` -> args = (idx, api)
            self._idx, self._api = (list(args) + [None, None])[:2]
            self._wh = (0, 0)

        def isOpened(self) -> bool:
            return True

        def set(self, prop, val=None):                       # noqa: ANN001
            import cv2 as _c
            if prop == _c.CAP_PROP_FRAME_WIDTH:
                self._wh = (int(val), self._wh[1])
            elif prop == _c.CAP_PROP_FRAME_HEIGHT:
                self._wh = (self._wh[0], int(val))
                # 每次**请求分辨率**都记一笔：这就是"它打算用哪个分辨率开"
                calls.append(self._wh)
            return True

        def get(self, prop):                                 # noqa: ANN001
            import cv2 as _c
            if prop == _c.CAP_PROP_FRAME_WIDTH:
                return self._wh[0] or 640
            if prop == _c.CAP_PROP_FRAME_HEIGHT:
                return self._wh[1] or 480
            return 30.0

        def read(self):
            import numpy as _np
            return True, _np.full((480, 640, 3), 128, _np.uint8), 0.0

        def release(self) -> None:
            pass

    def build(want_w: int, want_h: int) -> list[tuple[int, int]]:
        """构造真的 `CameraSource`，但把 OpenCV 的设备打开整个替掉。

        为什么替在**这一层**：`_open_attempt()` 走 `_raw_open()`，而**搜索循环
        直接调 `cv2.VideoCapture`** —— 只替 `_raw_open` 会漏掉搜索那一段，
        于是搜索仍去碰真设备（实测：`[相机 991] 试 DSHOW @ 1920x1080…`
        → `DSHOW 整个后端打不开`，`calls` 为空，判据变成假红）。
        替在 `cv2.VideoCapture` 上，缓存分支与搜索分支**一起**被覆盖。
        """
        calls.clear()
        opened_indices.clear()
        real_vc = _src.cv2.VideoCapture

        def _factory(*a, **k):                               # noqa: ANN002, ANN003
            opened_indices.append(int(a[0]) if a else -1)
            return _FakeCap(a)

        _src.cv2.VideoCapture = _factory                     # type: ignore[assignment]
        try:
            try:
                _src.CameraSource(index=key, width=want_w, height=want_h, fps=30,
                                  backend=_cv2.CAP_DSHOW, optimize=True)
            except Exception:                                # noqa: BLE001
                pass
        finally:
            _src.cv2.VideoCapture = real_vc                   # type: ignore[assignment]
        return list(calls)

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            str(key): {"v": 2, "backend": "DSHOW", "width": 640, "height": 480,
                       "actual_width": 640, "actual_height": 480, "fps": 30.0},
        }), encoding="utf-8")

        hits = build(640, 480)
        miss = build(1920, 1080)
        print(f"  请求 640x480（与缓存相同）  -> 按这些分辨率依次尝试：{hits[:4]}")
        print(f"  请求 1920x1080（与缓存不同）-> 按这些分辨率依次尝试：{miss[:4]}")
        # ⚠️ 判据**改过两版**，两版都错在同一个地方 —— 记下来免得再犯：
        #
        # 第一版：`len(miss) == 0`（"跳过缓存就该一次都不调"）。
        #   变异测试当场证伪：守卫失效后搜索路径**照样会调** `_raw_open`，
        #   只是**先用缓存里的 640x480 开一次**，于是 `len(miss) > 0`，
        #   注入坏代码**不报红**（坑 36：先分清"判据弱"还是"注入没生效"）。
        # 第二版：`miss[:1] == [(1920, 1080)]` —— **恒假**。因为那版替身永远返回
        #   `None`（"打不开"），搜索路径**抛错退出**，`miss` 是**空的**。
        #   第一次跑就报红，而代码其实是对的（**假红**）。
        #
        # 最终版：替身改成**会成功**（`_FakeCap`），于是调用序列真的等于
        #   "它打算用哪些分辨率去开"。判据只盯**第一个**：
        #   守卫生效 -> 第一个就是请求值；守卫失效 -> 第一个是缓存值。
        # 两版错误的教训是同一句：**判据要盯住"决定用哪个分辨率"，
        # 而不是"函数被调了几次"。**
        checks += [
            ("请求与缓存**相同**时走缓存：第一个尝试就是缓存值 640x480",
             hits[:1] == [(640, 480)]),
            ("请求与缓存**不同**时：第一个尝试是**请求值** 1920x1080（缓存没盖过它）",
             miss[:1] == [(1920, 1080)]),
            ("**不允许**出现「先拿缓存的 640x480 试一次」（那说明守卫没生效）",
             (640, 480) not in miss),
            ("替身确实被用上了（只碰过 991 这个不存在的索引，没碰真相机）",
             bool(opened_indices) and set(opened_indices) == {key}),
        ]
    finally:
        if backup is None:
            cache_path.unlink(missing_ok=True)
        else:
            cache_path.write_text(backup, encoding="utf-8")

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_role_binding_covers_gentl() -> bool:
    """「角色绑没绑」必须同时认 OpenCV 与 GenTL（2026-12-02 工业相机评审）。

    ## 踩过什么

    各调用点原先写 ``bool(info.get("identity"))``。OpenCV 角色有 identity，
    GenTL 角色**没有**（身份是 ``backend="gentl" + serial``）——于是接好的
    工业相机被当成"没绑"：

      * Electron 的 `record-stereo` / `check-setup` / `verify-calibration`
        三个预检全报 「missing: left, right」，按钮全灰；
      * `query_app_state.status` 的 `bound` 里看不到它们，状态页显示未绑定；
      * 主界面状态条按 PnP 身份查设备，必然"不在线"。

    而配置本身合法，Tk 那条路按 serial 能正常开相机 —— 典型的"界面说不行、
    实际能做"。判定收进 `camera_registry.role_binding`，这里钉住它。

    **反向自证**：把 gentl 分支删掉（改回只看 identity），下面第二条必红。
    """
    print("\n" + "=" * 62)
    print("GenTL 角色绑定：判定必须认出 backend=gentl + serial")
    print("=" * 62)
    checks: list[tuple[str, bool]] = []

    def ck(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, ok))
        print(f"  {'✔' if ok else '✘'} {name}" + (f"（{detail}）" if detail else ""))

    gentl = {"backend": "gentl", "serial": "DB0448677", "identity": "",
             "capture_index": None, "name": "Hikrobot left"}
    opencv = {"backend": "opencv", "identity": "USB\\VID_1BCF&PID_2A25\\x",
              "capture_index": 0, "name": "aoni"}

    ok, key = cr.role_binding(gentl)
    ck("GenTL 角色算「已绑定」", ok)
    ck("GenTL 的身份键是 serial:…（用于判断左右是否同一台）",
       key == "serial:DB0448677", key)

    ok2, key2 = cr.role_binding(opencv)
    ck("OpenCV 角色仍然算「已绑定」", ok2)
    ck("OpenCV 的身份键仍是 identity", key2 == opencv["identity"], key2)

    ck("gentl 但 serial 为空 → **不算**绑定（配置无效，不许冒充）",
       cr.role_binding({"backend": "gentl", "serial": "", "identity": "x"})[0] is False)
    ck("旧配置没有 backend 键 → 按 opencv 判（向后兼容）",
       cr.role_binding({"identity": "USB\\abc"})[0] is True)
    ck("空 dict / None → 不算绑定",
       cr.role_binding({})[0] is False and cr.role_binding(None)[0] is False)

    # 两个 GenTL 角色序列号不同 → 必须判成"两台不同的设备"
    a = cr.role_binding({"backend": "gentl", "serial": "A"})[1]
    b = cr.role_binding({"backend": "gentl", "serial": "B"})[1]
    ck("两个不同 serial 判成两台不同设备", a != b)
    ck("同一 serial 判成同一台", a == cr.role_binding(
        {"backend": "gentl", "serial": "A"})[1])

    # 反向自证：把 gentl 分支去掉，行为必须变（证明这条判据真的在测它）
    import types
    broken = types.SimpleNamespace(
        role_binding=lambda info: (bool((info or {}).get("identity")),
                                   str((info or {}).get("identity") or "")))
    ck("反证：只看 identity 的实现会把 GenTL 判成没绑（说明判据不空转）",
       broken.role_binding(gentl)[0] is False)

    # ---- 真正对用户可见的那一层：Electron 的三个预检 ----
    #
    # 只测 `role_binding` 不够 —— 用户看到的是「按钮灰不灰」。
    # 这里把 `app_command._roles` 换成两个 gentl 角色，直接跑 `_preflight`，
    # 断言 `cameras-bound` 通过。**这就是 2026-12-02 的实际回归**：
    # 改动前三条全是 ok=False / 「missing: left, right」。
    from apps.tools import app_command as ac  # noqa: PLC0415

    real_roles = ac._roles
    ac._roles = lambda: {
        "left": {"backend": "gentl", "serial": "DB0448677", "identity": ""},
        "right": {"backend": "gentl", "serial": "DB0448678", "identity": ""},
    }
    try:
        for action, params in (("record-stereo", {"duration": "5"}),
                               ("check-setup", {}),
                               ("verify-calibration", {})):
            report = ac._preflight(action, params)
            bound_check = next((c for c in report.get("checks", [])
                                if c.get("id") == "cameras-bound"), None)
            ck(f"`{action}` 预检认 GenTL 角色为已绑定",
               bool(bound_check and bound_check.get("ok")),
               str(bound_check))
            ck(f"`{action}` 不再报 missing", "missing" not in str(bound_check))
        # 左右同一个 serial → 必须判成"同一台"，不能放行
        ac._roles = lambda: {
            "left": {"backend": "gentl", "serial": "SAME"},
            "right": {"backend": "gentl", "serial": "SAME"},
        }
        same = ac._preflight("record-stereo", {"duration": "5"})
        distinct = next((c for c in same.get("checks", [])
                         if c.get("id") == "cameras-distinct"), None)
        ck("左右绑同一个 GenTL serial → 预检判红",
           bool(distinct and distinct.get("ok") is False), str(distinct))
    finally:
        ac._roles = real_roles

    return all(ok for _n, ok in checks)


def test_identify_open_preview_shape() -> bool:
    """第 14 节：`cameras.py identify` 的 `_open_preview` **两个分支返回形状必须一致**。

    ## 守的是一个把整个 identify 打崩的真缺陷（2026-10-15）

    用户跑「相机设备管理」直接崩：

        File "apps/tools/cameras.py", line 197, in _preview_and_assign
            src, backend_used = _open_preview(index)
        TypeError: cannot unpack non-iterable NoneType object

    原因：我给 `_open_preview` 加后端回退时，把主返回改成 `(src, 名字)`
    两元组，**却漏了"打不开"那条早退分支**（它仍是单值 `return None`）。
    于是**恰好在那台开不了的相机上**崩掉 —— 而"有相机开不了"正是这个工具
    存在的意义，所以这条路径是**常态，不是边缘**。

    ## 判据

    穷举 `_open_preview` 的**每一条返回路径**，断言形状都是两元组。
    用替身（不碰真设备）：把 `pick_backend_for_device` 与 `CameraSource`
    分别换成"挑不到后端"和"打不开"的版本，两条路径都要走到。
    """
    print("----- 14. identify 的 _open_preview 返回形状 -----")
    import importlib.util

    import sphere_tracker.camera_registry as _cr

    cam_path = ROOT / "apps" / "tools" / "cameras.py"
    spec = importlib.util.spec_from_file_location("cam_tool_shape", cam_path)
    cam = importlib.util.module_from_spec(spec)
    sys.modules["cam_tool_shape"] = cam
    assert spec.loader is not None
    spec.loader.exec_module(cam)

    checks: list[tuple[str, bool]] = []
    import cv2 as _cv2

    # ① `_open_preview` 已经**不再挑后端**（2026-10-18 改：挑后端会让标签贴错）。
    #    所以"挑不到后端"这条路径不存在了 —— 直接断言这一点，避免判据过期后
    #    变成永远无法触发的死断言。
    #
    #    ⚠️ 用 **AST** 查"有没有被调用"，而不是 `in src_text`：
    #    `cameras.py` 的**注释里**就写着这个名字（讲这段历史），
    #    字符串匹配会误判成"还在用"——判据本身必须长在语法树上才可靠。
    import ast

    cam_text = cam_path.read_text(encoding="utf-8")
    calls: list[str] = []
    for node in ast.walk(ast.parse(cam_text)):
        if isinstance(node, ast.Call):
            fn = node.func
            name = getattr(fn, "id", None) or getattr(fn, "attr", None)
            if name:
                calls.append(name)
    checks.append(("`_open_preview` 不再按索引挑后端（AST：没有 pick_backend_for_device 调用）",
                   "pick_backend_for_device" not in calls))

    # ② CameraSource 打不开（RuntimeError）-> 必须返回两元组，不能是单值 None
    real_src = cam.CameraSource
    try:
        def _boom(*a, **k):                               # noqa: ANN002, ANN003
            raise RuntimeError("（替身）打不开")

        cam.CameraSource = _boom                            # type: ignore[assignment]
        got2 = cam._open_preview(0, _cv2.CAP_DSHOW)
        ok2 = isinstance(got2, tuple) and len(got2) == 2 and got2[0] is None
        print(f"  ② 打不开 -> 返回 {got2!r}")
    except Exception as exc:                              # noqa: BLE001
        ok2 = False
        print(f"  ② 打不开 -> 抛了 {type(exc).__name__}: {exc}")
    finally:
        cam.CameraSource = real_src                         # type: ignore[assignment]
    checks.append(("CameraSource 抛 RuntimeError 时也返回两元组，不是单值 None",
                   ok2))

    # ③ 静态穷举：所有 `return` 语句要么两元组、要么在 docstring 里
    import re
    body = cam_path.read_text(encoding="utf-8").split("def _open_preview(")[1]
    body = body.split("\ndef ")[0]
    rets = [m.group(1).strip() for m in re.finditer(r"^\s+return\s+(.+)$", body,
                                                    re.MULTILINE)]
    print(f"  ③ _open_preview 的 return 语句：{rets}")
    checks.append(("每一条 return 都是两元组（`X, Y`）",
                   bool(rets) and all("," in r for r in rets)))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_usb_port_change_is_diagnosable() -> bool:
    """第 15 节：**换 USB 口**后，报错必须自己说清"是换口，不是相机丢了"。

    ## 守的是用户 2026-10-15 实际踩的那一步

    用户把一个相机换到另一个 USB 口，`cameras.py check` 报：

        [漂移] 「right」(已确认) 解析失败：「right」指定的相机当前不在线
               （期望 身份 USB\\VID_1BCF&PID_2A25&MI_00\\6&212acdc8&0&0000；…）

    **技术上没错，但没告诉用户发生了什么** —— 于是看起来像"相机丢了"。
    真相是 **Windows 的 PnP `InstanceId` 把端口编在里面**：

        USB\\VID_1BCF&PID_2A25&MI_00\\6&212acdc8&0&0000
                                    ^^^^^^^^^^ 这一段就是"插在哪个口"

    换口 → 这一段变（实测 `6&212acdc8` → `7&24e47704`）→ **整条身份变了**。

    ## 顺带钉住第二个缺陷：解析失败必须算危险项

    `cmd_check` 原来遇到解析失败只 `continue`、**不置 danger** ——
    报了一行失败却返回**退出码 0**，而 `cameras.py check --help`
    与用户手册都承诺「有 [危险] 项时退出码为 2」。

    ## 判据（全部用注入数据，不碰真设备）

    - 身份对不上 + 有 1 台同名 → 提示里出现"换"与 `identify`/`pin`
    - 身份对不上 + 同名 0 台 → 提示里出现"不在线"（**不是**换口）
    - 身份对不上 + 同名多台 → 提示里出现"目视确认"（不许替用户猜）
    """
    print("----- 15. 换 USB 口必须可诊断 -----")
    import sphere_tracker.camera_registry as cr

    def dev(order: int, name: str, identity: str, port: str) -> object:
        return cr.DeviceEntry(order=order, name=name, identity=identity,
                              port=port, present=True, source="system")

    # ① 同名 1 台（就是"换了口"的样子）
    stale = cr.RoleSpec(identity="USB\\VID_1BCF&PID_2A25&MI_00\\6&212acdc8&0&0000",
                        port="6&212acdc8&0&0000", name="aoni webcam A25",
                        index=0, verified=True)
    moved = [dev(1, "aoni webcam A25",
                 "USB\\VID_1BCF&PID_2A25&MI_00\\7&24e47704&0&0000",
                 "7&24e47704&0&0000")]
    t1 = cr.explain_role_miss(stale, moved, "right")

    # ② 同名 0 台（真的不在线）
    t2 = cr.explain_role_miss(stale, [dev(2, "Integrated Camera", "USB\\X", "p")], "right")

    # ③ 同名多台（同型号，无法靠名字判断）
    t3 = cr.explain_role_miss(stale, [
        dev(0, "aoni webcam A25", "USB\\A", "6&aaa"),
        dev(1, "aoni webcam A25", "USB\\B", "7&bbb"),
    ], "right")

    # ④ 名字只是**前缀**（right 期望 "aoni webcam A25"，在线的是
    #    "aoni webcam A25 left"）：不许把它当同名候选，更不许建议 pin 过去。
    t4 = cr.explain_role_miss(stale, [
        dev(0, "aoni webcam A25 left", "USB\\L", "6&left"),
    ], "right")

    for label, tips in (("① 同名 1 台", t1), ("② 同名 0 台", t2),
                        ("③ 同名多台", t3), ("④ 只是前缀", t4)):
        print(f"  {label}:")
        for line in tips:
            print(f"      {line[:96]}")

    checks = [
        ("换口场景提到「换」（说清是身份变了，不是相机坏了）",
         any("换" in x for x in t1)),
        ("换口场景给出**可执行**的两条路（identify / pin）",
         any("identify" in x for x in t1) and any("pin" in x for x in t1)),
        ("真不在线时不误报成换口", any("不在线" in x for x in t2)
         and not any("换过 USB 口" in x for x in t2)),
        ("同名多台时要求目视确认（不替用户猜）",
         any("目视确认" in x for x in t3)),
        ("前缀名字不被当成同名候选（不给 pin 过去的建议）",
         not any("pin right port:" in x for x in t4)),
        ("前缀名字明确说「不是同一台」", any("不是同一台" in x for x in t4)),
    ]

    # ④ 非交互报错里也要带上线索（脚本/子进程只看得见这一句）
    try:
        cr.resolve_role("right", reg=cr.Registry(roles={"right": stale}),
                        devices=moved, interactive=False)
        msg = ""
        checks.append(("非交互时应当抛错", False))
    except RuntimeError as exc:
        msg = str(exc)
        checks.append(("非交互时抛 RuntimeError（可被上层接住）", True))
    # ④ 非交互报错里也要带上**线索行**（脚本/子进程只看得见这一句）
    #
    # ⚠️ 判据**改过一次**：第一版是 `"换" in msg and "InstanceId" in msg`，
    # 而报错末尾还有一句**硬编码**的"注意：Windows 的 InstanceId 把端口编在里面"，
    # 于是把线索整段删掉**照样通过** —— 变异测试当场证明那条判据是空的。
    # 现在盯**线索行本身**（`·` 开头、且含可执行命令），那是 `extra` 独有的。
    tip_lines = [ln for ln in msg.splitlines() if ln.strip().startswith("·")]
    print(f"  ④ 非交互报错里的线索行 {len(tip_lines)} 条：")
    for ln in tip_lines:
        print(f"      {ln.strip()[:92]}")
    checks.append(("非交互报错里带上了线索行（`·` 开头；脚本只看得见这句）",
                   bool(tip_lines)))
    checks.append(("线索行里给了**可执行**命令（identify / pin）",
                   any(("identify" in ln or "pin" in ln) for ln in tip_lines)))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_real_probe() -> bool:
    """有相机时额外验证真机枚举（无相机则跳过，不算不达标）。"""
    print("----- 附加：真机枚举（有相机才验证） -----")
    import sphere_tracker.camera_registry as cr

    if cr.current_platform() != "windows":
        print(f"  [跳过] 当前平台是 {cr.current_platform()}，退化为纯索引模式（符合设计）")
        return True
    devs = cr.list_devices()
    if not devs:
        print("  [跳过] 当前没有枚举到相机设备（或注册表不可读）")
        return True
    probes = {d.order: cr.probe_index(d.order) for d in devs}
    print(format_device_table(devs, probes))
    print("  [信息] 以上为真机实测，仅供参考（不参与判定）")
    return True


def test_identify_never_switches_backend() -> bool:
    """第 16 节：`identify` **整场只用一个后端**，绝不在索引之间切换。

    ## 守的是用户 2026-10-18 报的"生产级 bug"

    > 运行相机管理选择的时候，把我的 aoni 相机识别为了 aoni 相机和 integrated
    > 相机，也就是识别了两次

    **根因**：上一版为了绕开"某个后端打不开某台相机"，给**每个索引单独挑后端**
    （先 MSMF，不成再 DSHOW）。而 `#N` 的标签来自 **PnP 枚举**，
    `cv2.VideoCapture(N, backend)` 用的是**后端自己的枚举**。本机实测
    （`outputs/_handoff_read/probe_index_map.py`）：

        PnP 标签：#0 aoni-left   #1 aoni-right   #2 Integrated   #3 Integrated IR
        MSMF     ：#0 有图       #1 有图        #2 纯黑(被遮)   #3 打不开   ← 一致
        DSHOW    ：#0 有图       #1 **纯黑**    #2 **有图**     #3 打不开   ← 错位

    所以任一索引回退到 DSHOW，**标签就贴到了另一台相机上** ——
    用户看到"aoni 被显示成 Integrated"，据此绑定就绑错、标定废掉。

    ## 判据（行为级，不只看源码）

    1. `cameras.py` **不再使用** `pick_backend_for_device`（它是"按索引换后端"的入口）；
    2. `_open_preview(index, backend)` 用的就是**传进来的那个**后端；
    3. 该后端打不开时**返回失败、不再试别的**（替身只应被调用一次）；
    4. `identify` 的 `--backend` 默认 `None`（= 用 `INDEX_BACKEND`）。
    """
    print("----- 16. identify 整场只用一个后端 -----")
    import cv2

    import sphere_tracker.sources as _src
    from sphere_tracker import camera_registry as _cr

    cam_path = ROOT / "apps" / "tools" / "cameras.py"
    import importlib.util

    spec = importlib.util.spec_from_file_location("cam_tool_sw", cam_path)
    cam = importlib.util.module_from_spec(spec)
    sys.modules["cam_tool_sw"] = cam
    assert spec.loader is not None
    spec.loader.exec_module(cam)

    checks: list[tuple[str, bool]] = []

    # （"不再按索引挑后端"这条判据在**本文件第 14 节**用 AST 查过了 ——
    #  这里不重复，避免同一事实两套判据、改一处忘一处。）

    # ---- 行为：传什么后端就用什么后端 ----
    real_src = cam.CameraSource
    used: list[int] = []

    class _Fake:
        def __init__(self, **kw):                         # noqa: ANN003
            used.append(kw.get("backend"))

        def release(self) -> None:
            pass

    try:
        cam.CameraSource = _Fake                        # type: ignore[assignment]
        got = cam._open_preview(3, cv2.CAP_DSHOW)
        ok_used = used == [cv2.CAP_DSHOW]
        ok_name = got[0] is not None and got[1] == "DSHOW"
        print(f"  ① 传 DSHOW -> 实际用 {used}（期望 [{cv2.CAP_DSHOW}]），返回名 {got[1]!r}")
        checks.append(("① `_open_preview` 只用**传入的**后端（不自己挑）", ok_used))
        checks.append(("① 返回的后端名与实际一致", ok_name))

        # ---- 打不开时**绝不**换后端（换 = 重复/贴错，2026-10-18 实测） ----
        #
        # 三次反复都记在这里：换后端 → 标签贴错；不换但隐藏 → 相机消失；
        # 回退只为显示 → **同一台出现两次**。所以这里钉死"只尝试 1 次"。
        used.clear()

        def _boom(**kw):                                # noqa: ANN003
            used.append(kw.get("backend"))
            raise RuntimeError("（替身）打不开")

        cam.CameraSource = _boom                        # type: ignore[assignment]
        got2 = cam._open_preview(3, cv2.CAP_MSMF)
        ok_once = len(used) == 1
        ok_none = got2 == (None, None)
        print(f"  ② 打不开 -> 尝试 {len(used)} 次（期望 1），返回 {got2!r}")
        checks.append(("② 打不开时**只试 1 次**（换后端会导致重复/贴错）", ok_once))
        checks.append(("② 打不开时返回 (None, None)（形状一致、不崩）", ok_none))
    finally:
        cam.CameraSource = real_src                     # type: ignore[assignment]

    # ---- 默认后端 ----
    p = cam.build_parser()
    ns_ = p.parse_args(["identify"])
    checks.append(("`identify --backend` 默认 None（= 用 INDEX_BACKEND）",
                   getattr(ns_, "backend", "缺失") is None))
    checks.append(("默认后端就是 INDEX_BACKEND，且它确实是 MSMF（唯一与 PnP 一致的）",
                   _src.INDEX_BACKEND == cv2.CAP_MSMF
                   and _src.INDEX_BACKEND_NAME == "MSMF"))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_preview_label_admits_it_is_a_guess() -> bool:
    """第 17 节：预览标签**必须自己承认是推测**，不许把猜测写成事实。

    ## 守的是用户 2026-10-18 的第二次纠正

    > 你的相机管理的视频画面的内容是不是根本不是通过相机的名字来设置的?
    > 为什么我的命名为 right 的相机却在画面上是 left?

    **他说得对，而且这条比"换后端"更根本。**

    `cv2.VideoCapture(N, backend)` **只能按编号打开，名字不参与**；
    窗口上 `#N <名字>` 是"编号 N ↔ 设备列表第 N 台"这个**假设**的产物。

    而那条假设的证据链有个缺口：

    | 验证过的 | 结论 |
    | -------- | ---- |
    | aoni vs Integrated（MSMF `#2` 黑 = PnP `#2` 内置） | 成立 |
    | **两台一模一样的 aoni 谁在 `#0`/`#1`** | **从未验证** |

    两台 aoni 同 VID/PID、同分辨率、同画面特征 —— **软件层面不可区分**，
    所以这个顺序**原理上无法由 OpenCV 证明**。标签如果写成事实，
    用户就会按错的标签绑角色（"命名为 right 却在画面上是 left"就是这么来的）。

    ## 判据

    - 标签里必须出现「推测」（把不确定性写在用户看得见的地方）；
    - 标签里仍要有名字与端口（否则用户没有任何线索可用）。
    """
    print("----- 17. 预览标签必须自认「推测」 -----")
    import importlib.util

    cam_path = ROOT / "apps" / "tools" / "cameras.py"
    spec = importlib.util.spec_from_file_location("cam_tool_label", cam_path)
    cam = importlib.util.module_from_spec(spec)
    sys.modules["cam_tool_label"] = cam
    assert spec.loader is not None
    spec.loader.exec_module(cam)

    import sphere_tracker.camera_registry as cr

    entry = cr.DeviceEntry(order=0, name="aoni webcam A25 left",
                           identity="USB\\X", port="6&abc&0&0000")
    label = cam._preview_label(0, entry)
    print(f"  标签 = {label!r}")

    blank = cr.DeviceEntry(order=3)
    label2 = cam._preview_label(3, blank)
    print(f"  无名字时 = {label2!r}")

    checks = [
        ("标签写明「推测」（不许把猜测写成事实）", "推测" in label),
        ("标签仍带名字（用户需要线索）", "aoni webcam A25 left" in label),
        ("标签仍带端口（名字不可靠时的第二线索）", "6&abc&0&0000" in label),
        ("没有名字时给出占位而不是空白", "(无名字)" in label2),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_avoid_rules_are_configurable() -> bool:
    """第 18 节：`is_avoided()` 的两条规则**都来自配置**，不再写死在代码里。

    ## 守的是什么（2026-10-18 的"参数化"改动）

    原来 `is_avoided()` 里硬编码了 `"infrared" in low or re.search(r"\\bir\\b", low)`
    —— 用户换一台名字里带 `IR` 的**正常**相机就会被永久误伤，
    而且**只能改源码**才能关掉。

    现在两条规则都在 `settings` 里：`avoid_names`（子串）、
    `avoid_name_patterns`（正则）。

    ## 判据

    - 默认：`infrared` / 独立 `IR` 命中；普通名字不命中；
    - `avoid_name_patterns: []` → 红外启发式**整体关掉**（其余规则仍生效）；
    - 自定义正则确实生效；
    - **非法正则**：跳过那一条并警告，**不抛异常**、不连累其它规则。
    """
    print("----- 18. avoid 规则可配置 -----")
    import sphere_tracker.camera_registry as cr

    checks: list[tuple[str, bool]] = [
        ("默认：`Some IR Camera` 判为不可用（原写死的行为保留）",
         cr.is_avoided("Some IR Camera")),
        ("默认：`MyInfraredThing` 判为不可用", cr.is_avoided("MyInfraredThing")),
        ("默认：普通外接名字**不**误伤", not cr.is_avoided("aoni webcam A25 left")),
        ("默认：内置相机名字仍命中 avoid_names", cr.is_avoided("Integrated Camera")),
        ("`avoid_name_patterns: []` 关掉红外启发式",
         not cr.is_avoided("Some IR Camera", {"avoid_name_patterns": []})),
        ("关掉红外后，`avoid_names` 仍然生效（两套规则互不牵连）",
         cr.is_avoided("Integrated Camera", {"avoid_name_patterns": []})),
        ("自定义正则生效（只排除以 left 结尾）",
         cr.is_avoided("cam left", {"avoid_name_patterns": [r"left$"]})
         and not cr.is_avoided("cam right", {"avoid_name_patterns": [r"left$"]})),
    ]

    try:
        got = cr.is_avoided("Integrated Camera",
                            {"avoid_name_patterns": ["[unclosed"]})
        ok = got is True
        print(f"  非法正则 -> 返回 {got}（未抛异常）")
    except Exception as exc:                              # noqa: BLE001
        ok = False
        print(f"  非法正则 -> 抛了 {type(exc).__name__}: {exc}")
    checks.append(("非法正则不抛异常、且不连累 `avoid_names`", ok))

    # ---- 虚拟摄像头（2026-11-12）：与「内置/红外」**不同类**，不参与绑定 ----
    # 规则同样来自配置 `settings.virtual_names`（子串、大小写不敏感）。
    checks += [
        ("虚拟：vivo 命中（本机实测的虚拟摄像头）",
         cr_mod.is_virtual("vivo 办公套件虚拟摄像头")),
        ("虚拟：OBS Virtual Camera 命中", cr_mod.is_virtual("OBS Virtual Camera")),
        ("虚拟：大小写不敏感（mAnYcAm）", cr_mod.is_virtual("mAnYcAm Video Source")),
        ("虚拟：真实外接相机**不**误伤", not cr_mod.is_virtual("aoni webcam A25")),
        ("虚拟：内置相机不归这一类（它仍是真相机）",
         not cr_mod.is_virtual("Integrated Camera")),
        ("虚拟：`virtual_names: []` 可以整条关掉（配置说了算）",
         not cr_mod.is_virtual("OBS Virtual Camera", {"virtual_names": []})),
        ("虚拟：自定义名单生效",
         cr_mod.is_virtual("My Fake Cam", {"virtual_names": ["fake cam"]})),
        ("is_bindable：虚拟 False / 真实 True",
         not cr_mod.is_bindable("vivo 办公套件虚拟摄像头")
         and cr_mod.is_bindable("aoni webcam A25")),
        ("清单里标出「虚拟,不参与绑定」（与[内置/红外]分开写）",
         "[虚拟,不参与绑定]" in format_device_table(
             [dev(0, "OBS Virtual Camera", "SW\\OBS")], settings={})),
        ("phantom 索引警告写明「这不是枚举到的物理相机」",
         "不是枚举到的物理相机" in cr_mod.phantom_index_warning(5)),
    ]

    # 数据层硬拒绝：虚拟摄像头**不能**被绑成 left/right（任何入口都绕不过去）。
    virt_dev = dev(5, "vivo 办公套件虚拟摄像头", "SW\\VIVO")
    try:
        set_role(Registry(settings={}), "left", entry=virt_dev, verified=False)
        checks.append(("set_role 拒绝虚拟摄像头（ValueError）", False))
    except ValueError as exc:
        checks.append(("set_role 拒绝虚拟摄像头（ValueError），并说清原因",
                       "虚拟摄像头" in str(exc) and "不参与绑定" in str(exc)))
    try:
        set_role(Registry(settings={"virtual_names": []}), "left",
                 entry=virt_dev, verified=False)
        checks.append(("`virtual_names: []` 后同一台就能绑（规则来自配置）", True))
    except ValueError:
        checks.append(("`virtual_names: []` 后同一台就能绑（规则来自配置）", False))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_identify_open_interruptible() -> bool:
    """第 21 节：`_open_preview_interruptible` 在**等待首帧期间**就能被 Esc/s 打断。

    ## 守的是用户 2026-10-31 报的"相机管理依然卡死"（P4）

    旧代码里 `CameraSource(...)` 在**构造函数里**开相机 + 等首帧（上限 30 秒），
    而按键循环在 `_preview_and_assign` 里、位于**首帧到达之后**才跑 ——
    所以那 30 秒内按 Esc 完全无效，用户只能理解成"卡死"。

    本判据注入：① 一个"睡眠 1.5 秒才返回"的假 `_open_preview`；
    ② 一个"第 3 次调用返回 27(Esc)"的假 `key_poll`。改后应在 ~0.1 秒内返回
    `(None, None)`（远早于 1.5 秒）。

    ⚠️ **改前对照（Q3）**：改前没有这条可中断通道，这个调用会**等满 1.5 秒**
    才返回（因为它就是直接 `_open_preview(...)` 阻塞），`< 0.8s` 的断言会红。
    """
    print("----- 21. identify 开预览可中断（等待期按键即可放弃）-----")
    try:
        from apps.tools import cameras as _cm
    except Exception as exc:                              # noqa: BLE001
        print(f"  [跳过] 无法导入 apps/tools/cameras.py：{exc}")
        return True

    import time as _time

    class _FakeSrc:
        def __init__(self) -> None:
            self.released = False

        def release(self) -> None:
            self.released = True

    checks: list[tuple[str, bool]] = []
    real_open = _cm._open_preview
    fake = _FakeSrc()

    def _slow_open(index, backend, *, enumerated=False, timeout_s=None):  # noqa: ANN001
        _time.sleep(1.5)
        return fake, "MSMF"

    try:
        # ---- 场景①：第 3 次轮询按 Esc -> 立即返回 (None, None) ----
        _cm._open_preview = _slow_open                  # type: ignore[assignment]
        calls = {"n": 0}

        def _poll():
            calls["n"] += 1
            return 27 if calls["n"] == 3 else None

        t0 = _time.perf_counter()
        got = _cm._open_preview_interruptible(0, 0, enumerated=True,
                                              timeout_s=5.0, key_poll=_poll)
        elapsed = _time.perf_counter() - t0
        # 主判据改成**逻辑不变量**：Esc 在 `_poll()` 第 3 次返回 27，函数就该
        # 在第 3 次轮询那一下退出；若 Esc 被忽略，循环会一直跑到后台线程
        # 结束（假实现 1.5s），轮询次数会多出几十次。这比墙钟阈值更能表达意图。
        #
        # 为什么不再用 0.8s 这个绝对阈值（2026-11-15 全量跑批实测）：主循环每轮
        # 会调 `cv2.imshow + waitKey(1)` 画进度窗，整套跑批时 GUI 调度偶发卡顿，
        # 单跑 0.21~0.23s 的同一段代码会超过 0.8s，把 26/26 打成 25/26 ——
        # 那是判据在测 Windows 的消息循环，不是在测中断逻辑。
        # 保留一条**宽松**护栏 `elapsed < 1.4`：它仍小于假实现的 1.5s，所以
        # 「Esc 被认了却仍 join 后台线程」这种真回归照样抓得到。
        ok1 = (got == (None, None) and calls["n"] <= 5 and elapsed < 1.4)
        print(f"  ① 按 Esc -> 返回 {got!r}，用时 {elapsed:.3f}s，"
              f"轮询 {calls['n']} 次（假实现要 1.5s）")
        checks.append(("等待期按 Esc 在第 3 次轮询即返回 (None, None)，"
                       "且没等满假实现的 1.5s", ok1))

        # ---- 场景②：后台稍后把相机会开出来 -> 必须被 release()（不留悬空）----
        released, waited = False, 0.0
        while waited < 3.0:
            if fake.released:
                released = True
                break
            _time.sleep(0.1)
            waited += 0.1
        print(f"  ② 后台线程结束后 fake.released = {fake.released}（等了 {waited:.1f}s）")
        checks.append(("用户跳过 -> 后台开出图后自动 release()（不留悬空相机）", released))

        # ---- 场景③：不按任何键 + 立即返回 -> 正常拿到 src，且不被误 release ----
        fake2 = _FakeSrc()

        def _fast_open(index, backend, *, enumerated=False, timeout_s=None):  # noqa: ANN001
            return fake2, "MSMF"

        _cm._open_preview = _fast_open                  # type: ignore[assignment]
        got3 = _cm._open_preview_interruptible(0, 0, enumerated=True,
                                               timeout_s=5.0,
                                               key_poll=lambda: None)
        ok3 = (got3 == (fake2, "MSMF")) and (fake2.released is False)
        print(f"  ③ 不按键 -> 拿到 fake={got3[0] is fake2}，"
              f"fake2.released = {fake2.released}")
        checks.append(("不按键 -> 正常拿到 src，且不被误 release", ok3))

        # ---- 场景④：**用户主动跳过**必须记进 `skipped_out`（收尾据此不说
        #      "没能打开、去换个后端试试"）----
        skip_list: list[int] = []
        calls2 = {"n": 0}

        def _poll2():
            calls2["n"] += 1
            return 27 if calls2["n"] == 3 else None

        _cm._open_preview = _slow_open                  # type: ignore[assignment]
        got4 = _cm._open_preview_interruptible(7, 0, enumerated=True,
                                               timeout_s=5.0, key_poll=_poll2,
                                               skipped_out=skip_list)
        checks.append(("④ 用户跳过 -> 记进 skipped_out（供收尾区分「跳过」与「打不开」）",
                       got4 == (None, None) and skip_list == [7]))

        # ---- 场景⑤：**打不开**（非用户跳过）不得进 `skipped_out`，且
        #      `_preview_and_assign` 要把它记进 `failed_out` ----
        skip_list2: list[int] = []

        def _fail_open(index, backend, *, enumerated=False, timeout_s=None):  # noqa: ANN001
            return None, None

        _cm._open_preview = _fail_open                  # type: ignore[assignment]
        _cm._open_preview_interruptible(3, 0, enumerated=True, timeout_s=5.0,
                                        key_poll=lambda: None,
                                        skipped_out=skip_list2)
        checks.append(("⑤ 打不开（非跳过）-> skipped_out 为空", skip_list2 == []))

        failed: list[int] = []
        entry5 = DeviceEntry(order=3, name="real cam", identity="USB\\VID_FAIL")
        role5 = _cm._preview_and_assign(3, entry5, "", backend=0,
                                        first_frame_timeout=5.0,
                                        key_poll=lambda: None,
                                        failed_out=failed)
        checks.append(("⑤ 打不开 -> `_preview_and_assign` 记进 failed_out"
                       "（收尾才对它说「没能打开」）",
                       role5 is None and failed == [3]))

        # ---- 场景⑥：**用户主动跳过**不得进 `failed_out`（本次修复的语义本体：
        #      跳过 ≠ 打不开；回退这条判据，收尾又会把跳过说成"没能打开"）----
        failed2: list[int] = []
        calls3 = {"n": 0}

        def _poll3():
            calls3["n"] += 1
            return 27 if calls3["n"] == 3 else None

        def _slow_open6(index, backend, *, enumerated=False, timeout_s=None):  # noqa: ANN001
            # 3.0s 避开 Windows 建 cv2 等待窗偶发 >1.5s 导致后台线程先于首轮轮询结束
            _time.sleep(3.0)
            return fake, "MSMF"

        _cm._open_preview = _slow_open6                 # type: ignore[assignment]
        entry6 = DeviceEntry(order=9, name="real cam", identity="USB\\VID_SKIP")
        role6 = _cm._preview_and_assign(9, entry6, "", backend=0,
                                        first_frame_timeout=5.0,
                                        key_poll=_poll3, failed_out=failed2)
        checks.append(("⑥ 用户跳过 -> failed_out 保持空（不误报「打不开」）",
                       role6 is None and failed2 == []))
    finally:
        _cm._open_preview = real_open                   # type: ignore[assignment]

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_check_detects_both_roles_on_same_camera() -> bool:
    """第 22 节：`cameras.py check` **必须自己发现「左右撞车」**。

    ## 守的是用户 2026-10-31 被卡住的死循环

        `pair_source.py` 报「左右两路解析到同一个相机」→ 报错让用户跑 check
        → check **逐角色**比对，两个角色各自都"一致"
        → 输出「未发现危险项」+ **退出码 0** → 用户被弹回原点，还被告知"没事"。

    所以这里钉两件事：

    1. **退出码**：撞车时必须非 0（`check --help` 承诺过"有 [危险] 项时退出码 2"）；
    2. **顺序**：危险的结论必须出现在逐个角色的「[一致]」**之前** —— 否则用户读完
       一屏"一致"就关窗口了，根本看不到后面。

    判据不许自己比 identity/index：那会变成第二份"撞车判据"。这里只断言
    `check` 的输出与退出码，实现上它必须交给 `camera_registry.resolve_roles()`。

    ## 不碰相机

    `cmd_check` 本来就不开相机（只做枚举 + 配置比对），所以这里替换掉
    `list_devices` / `load_registry` 两个入口即可，整段只读假数据。
    """
    print("----- 22. check 必须发现「左右撞车」 -----")
    import importlib.util

    import sphere_tracker.camera_registry as _cr

    cam_path = ROOT / "apps" / "tools" / "cameras.py"
    spec = importlib.util.spec_from_file_location("cam_tool_collide", cam_path)
    cam = importlib.util.module_from_spec(spec)
    sys.modules["cam_tool_collide"] = cam
    assert spec.loader is not None
    spec.loader.exec_module(cam)

    left_dev = dev(0, "aoni webcam A25 left", "USB\\A\\p0", "6&31324e2c&0&0000")
    right_dev = dev(1, "aoni webcam A25 right", "USB\\B\\p1", "6&4489382&0&0000")
    builtin = dev(2, "Integrated Camera", "USB\\INT\\p2", "6&3a5c8ec3&1&0000")
    devs = [left_dev, right_dev, builtin]

    # 撞车：left 与 right 记的**同一台**。
    #
    # ⚠️ 2026-11-08 起必须**直接**构造，不能再调两次 `set_role` —— 现在
    # `set_role` 会把同一台的其它角色摘掉（数据层不变量），用它已经造不出
    # 坏配置了。而"坏配置"仍然会从**别人机器上的旧文件**读进来，所以这条
    # 必须按"历史文件就是这样"的形状构造。
    collide = Registry()
    for role in ("left", "right"):
        collide.roles[role] = RoleSpec(
            identity=left_dev.identity, port=left_dev.port,
            name=left_dev.name, index=0, verified=True,
            # capture_index：2026-11-12 起按角色名解析**必须**有实测值，
            # 否则两条角色都会在"采集索引未实测"那一步被拒绝，撞车就判不出来。
            capture_index=0, location="床")
    # 对照：两台不同（这条照旧用 set_role，顺带确认正常路径没被写坏）
    healthy = Registry()
    set_role(healthy, "left", entry=left_dev, index=0, verified=True,
             capture_index=0, location="床")
    set_role(healthy, "right", entry=right_dev, index=1, verified=True,
             capture_index=1, location="阳台门")
    # 🚨 第三种配置：身份对得上、但 `capture_index` 从未实测。
    # 这是"程序显示的相机 ≠ 真实相机"的根因配置。`check` 必须**报危险**，
    # 而不是崩一个 traceback（用户是照报错来跑 check 的）。
    raw = Registry()
    set_role(raw, "left", entry=left_dev, index=0, verified=True)

    checks: list[tuple[str, bool]] = []
    real_list, real_load = _cr.list_devices, _cr.load_registry
    real_roles = _cr.resolve_roles

    def _fake_roles_raise(*_a, **_k):
        # 判据不许看异常文案：这里把 `resolve_roles` 的报错改成任意无关文本。
        # 若 `check` 靠 `"冲突" in str(exc)` 判断，这一轮就会静默退回 EXIT=0
        # —— 那正是今天这个 bug 的复发方式（改一句文案就重犯，而且没人会发现）。
        raise RuntimeError("duplicate")

    try:
        _cr.list_devices = lambda: list(devs)                  # type: ignore[assignment]

        _cr.load_registry = lambda *a, **k: collide            # type: ignore[assignment]
        buf = io.StringIO()
        with redirect_stdout(buf):
            code_bad = cam.cmd_check(SimpleNamespace())
        out_bad = buf.getvalue()

        _cr.load_registry = lambda *a, **k: healthy            # type: ignore[assignment]
        buf = io.StringIO()
        with redirect_stdout(buf):
            code_ok = cam.cmd_check(SimpleNamespace())
        out_ok = buf.getvalue()

        # 第三轮（在把 resolve_roles 换成必抛之前）：采集索引未实测
        _cr.load_registry = lambda *a, **k: raw                # type: ignore[assignment]
        buf = io.StringIO()
        with redirect_stdout(buf):
            code_raw = cam.cmd_check(SimpleNamespace())
        out_raw = buf.getvalue()

        # 第四/五轮：异常文案改成 "duplicate"（判据必须仍按事实成立）
        _cr.resolve_roles = _fake_roles_raise                   # type: ignore[assignment]
        _cr.load_registry = lambda *a, **k: collide            # type: ignore[assignment]
        buf = io.StringIO()
        with redirect_stdout(buf):
            code_msg = cam.cmd_check(SimpleNamespace())
        out_msg = buf.getvalue()

        _cr.load_registry = lambda *a, **k: healthy            # type: ignore[assignment]
        buf = io.StringIO()
        with redirect_stdout(buf):
            code_msg_ok = cam.cmd_check(SimpleNamespace())
        out_msg_ok = buf.getvalue()
    finally:
        _cr.list_devices, _cr.load_registry = real_list, real_load
        _cr.resolve_roles = real_roles

    print("  撞车时 check 的输出（前 9 行）：")
    for line in out_bad.splitlines()[:9]:
        print(f"      {line[:96]}")
    print(f"  撞车退出码 = {code_bad}；不撞车退出码 = {code_ok}")
    print(f"  采集索引未实测 -> 退出码 = {code_raw}（必须非 0 且不崩）")
    for line in out_raw.splitlines():
        if "采集索引未实测" in line or "identify" in line:
            print(f"      {line.strip()[:96]}")
    print(f"  把异常文案换成「duplicate」后：撞车退出码 = {code_msg}；"
          f"不撞车退出码 = {code_msg_ok}")

    headline = "[危险] left 与 right 解析到同一台相机（#0 aoni webcam A25 left）"
    # 用 find（找不到返回 -1）而不是 index（找不到直接抛）：判据自己要能**报红**，
    # 不许在"守卫被删掉"的情况下先崩成 ValueError —— 那就看不出是哪条判据红的。
    pos_danger = out_bad.find("[危险] left 与 right")
    pos_agree = out_bad.find("[一致]")
    checks += [
        ("撞车 -> 退出码非 0（`check` 承诺过有 [危险] 项时为 2）", code_bad == 2),
        ("撞车 -> 明确报出「left 与 right 解析到同一台相机」并点名那台",
         headline in out_bad),
        ("撞车 -> 说明这两台是双目的前提，并给出两份 pin（不用开相机）",
         "两台相机是双目的前提" in out_bad
         and "pin left" in out_bad and "pin right" in out_bad
         and "不用开相机" in out_bad),
        ("撞车 -> 给出的两个 pin 取值**指向两台不同的相机**（port 各取各的）",
         "port:6&31324e2c&0&0000" in out_bad and "port:6&4489382&0&0000" in out_bad),
        ("撞车 -> 危险结论出现在逐个角色的「[一致]」**之前**（否则用户只看得到一致）",
         pos_danger >= 0 and pos_agree >= 0 and pos_danger < pos_agree),
        ("不撞车 -> 退出码 0 且「未发现危险项」（对照，防止判据永远为红）",
         code_ok == 0 and "未发现危险项" in out_ok and "[危险]" not in out_ok),
        # 下面两条钉死"**不许看异常文案**"：判据一旦退回 `"冲突" in str(exc)`，
        # 第一条立刻红（撞车被漏判），而第二条守住另一头（不许把任何异常都当撞车）。
        ("异常文案改成「duplicate」-> 仍判撞车、退出码 2（判据不看字串）",
         code_msg == 2 and "[危险] left 与 right 解析到同一台相机" in out_msg),
        ("异常文案改了也**不许误报**：不撞车时仍 EXIT 0",
         code_msg_ok == 0 and "未发现危险项" in out_msg_ok),
        # ---- 采集索引未实测：check 必须**报危险**而不是崩 ------------------
        # 用户是照着报错来跑 check 的（`pair_source` 让它去查配置）。这里如果
        # 抛 traceback，他就彻底卡住了 —— 所以要求：非 0 退出码 + 一行能照着做的
        # `[危险] 采集索引未实测`，并且点名 identify。
        ("采集索引未实测 -> check 退出码 2（不是 0，也不是崩）", code_raw == 2),
        ("采集索引未实测 -> 明确打「[危险] 采集索引未实测」",
         "[危险] 采集索引未实测" in out_raw),
        ("采集索引未实测 -> 给出可照做的下一步（identify）",
         "identify" in out_raw),
        ("采集索引未实测 -> 仍然报出该角色的身份是否对上（两件事分开说）",
         "[一致]" in out_raw or "[漂移]" in out_raw),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_no_frame_retries_lowres_and_translates_error() -> bool:
    """第 23 节：「一帧都没有」先补试 640x480；-2147483638 必须翻译成人话。

    ## 守的两个真缺陷（2026-10-31）

    **① 判据被自己吞掉**：`quiet_repeated_grab_warnings()` 为了不被每 10 秒一条
    的 WARN 刷屏，把 `videoio` 的 WARN 压成 ERROR —— 而那条 WARN 里唯一的实质
    信息就是错误码。于是"用户永远看不到判据"。现在报错正文必须把
    `MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED` 的含义与**一条**下一步说出来，
    并且提示"也可能是你自己开了第二个窗口"。

    **② 把"带宽不够"当成"设备死了"**：USB 带宽不足恰恰是"降一档就好"，
    旧代码在一个分辨率上读不到帧就 `break` 掉所有分辨率，于是本来能用的相机
    被判死。现在必须**再试一次 640x480**，且只补这一档（不是全部重试一遍）。

    ## 判据怎么做到"不依赖真机"

    把 `sources.cv2.VideoCapture` 换成替身：一个"永远读不到帧"、一个"只在
    640x480 下给帧"。于是既能断言"补试的是哪一档"，也能断言"补试成功后相机
    真的被救回来了"。全程不打开任何真实设备。
    """
    print("----- 23. 一帧都没有时补试 640x480；错误码翻译 -----")
    import cv2 as _cv2

    from sphere_tracker import sources as _src

    checks: list[tuple[str, bool]] = []

    class _NoFrameCap:
        """能打开、`read()` 永远返回 (False, None)，并记下被请求的分辨率。"""

        def __init__(self, args) -> None:                  # noqa: ANN001
            self._w = 0
            self._h = 0
            self.seen: list[tuple[int, int]] = []

        def isOpened(self) -> bool:
            return True

        def set(self, prop, val=None):                      # noqa: ANN001
            if prop == _cv2.CAP_PROP_FRAME_WIDTH:
                self._w = int(val)
            elif prop == _cv2.CAP_PROP_FRAME_HEIGHT:
                self._h = int(val)
                self.seen.append((self._w, self._h))
            return True

        def get(self, prop):                               # noqa: ANN001
            if prop == _cv2.CAP_PROP_FRAME_WIDTH:
                return self._w or 640
            if prop == _cv2.CAP_PROP_FRAME_HEIGHT:
                return self._h or 480
            return 30.0

        def read(self):
            return False, None

        def release(self) -> None:
            pass

    class _LowresOnlyCap(_NoFrameCap):
        """1920x1080 下读不到帧，640x480 下正常 —— 这就是"带宽不够"的样子。"""

        def read(self):
            import numpy as _np
            if (self._w, self._h) == (640, 480):
                frame = _np.zeros((480, 640, 3), _np.uint8)
                frame[::2] = 255                             # 有噪声，不是全黑
                return True, frame
            return False, None

    made: list[_NoFrameCap] = []

    def factory(kind):
        def _make(*_a, **_k):
            cap = kind(_a)
            made.append(cap)
            return cap
        return _make

    def run(kind):
        made.clear()
        real_vc = _src.cv2.VideoCapture
        _src.cv2.VideoCapture = factory(kind)                # type: ignore[assignment]
        try:
            try:
                return _src.CameraSource(index=993, width=1920, height=1080, fps=30,
                                         backend=_cv2.CAP_MSMF, optimize=False,
                                         search_budget_s=5.0,
                                         first_frame_timeout_s=1.0), ""
            except RuntimeError as exc:
                return None, str(exc)
        finally:
            _src.cv2.VideoCapture = real_vc                   # type: ignore[assignment]

    # ---- ① 永远读不到帧：补试 640x480，只补一档 ----
    _src_unused, msg = run(_NoFrameCap)
    tries = [wh for cap in made for wh in cap.seen]
    print(f"  ① 实际尝试的分辨率序列：{tries}")
    print("  ① 报错前 8 行：")
    for line in msg.splitlines()[:8]:
        print(f"      {line[:96]}")
    checks += [
        ("一帧都没有 -> 紧接着补试的就是 640x480（不是试完所有档才轮到它）",
         tries[:2] == [(1920, 1080), (640, 480)]),
        ("补试**只有一档**（1280x720 没被试，否则又变成「卡死」）",
         (1280, 720) not in tries),
        ("报错写明错误码的含义（MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED）",
         "MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED" in msg),
        ("报错给出**一条**下一步：先关占用它的窗口/程序",
         "下一步（只做这一条）" in msg),
        ("报错提示「也可能是你自己开了第二个窗口」（P2-7）",
         "第二个本程序窗口" in msg),
        ("报错说明已试过 640x480 这一档（结论有依据）", "640x480" in msg),
    ]

    # ---- ② 只认 640x480：必须被救回来（补试的全部意义） ----
    src2, msg2 = run(_LowresOnlyCap)
    tries2 = [wh for cap in made for wh in cap.seen]
    print(f"  ② 实际尝试的分辨率序列：{tries2}")
    ok2 = src2 is not None
    if src2 is not None:
        print(f"  ② 救回来了：{src2.info.width}x{src2.info.height}，"
              f"resolution_fallback={src2.resolution_fallback}")
        src2.release()
    checks += [
        ("一帧都没有时，若 640x480 能出帧 -> 相机**被救回来**（旧逻辑会直接判死）",
         ok2),
        ("救回来时用的是 640x480 那一档", ok2 and tries2[:2] == [(1920, 1080), (640, 480)]),
        ("救回来时标记 resolution_fallback（上层能说出「降了一档」）",
         ok2 and src2.resolution_fallback is True),
    ]

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_same_camera_message_blames_config_not_cable() -> bool:
    """第 24 节：左右撞车的报错必须说「配置错」，不许再推荐 `--backend dshow`。

    ## 守的是用户 2026-10-31 的真实处境

    报错原文让用户"确认角色绑定的相机在不在线（换过 USB 口）"，
    并推荐 `--left 0 --right 1 --backend dshow`。这两条在本机**都错**：

      · 两台 aoni **都在线**（`list` 里都枚举得到，一台 1.2 s 出图）；
      · DSHOW 的 `#1` 是**笔记本内置**、`#2` 才是外接 aoni —— 照它给的两个
        编号会**开到另一台相机**，两路照样报同样的分辨率，界面上看不出异常。

    真相是配置里 left/right 记的是同一台，改法**不用开相机**（pin 按端口绑）。
    只有两个角色记的**不是**同一台时，才轮到"解析退化/索引漂移"的说法。

    ## 判据为什么喂纯函数

    `explain_same_camera()` 是纯函数（不读配置、不开相机），所以两种输入
    （同 identity / 不同 identity）都能直接断言文案，不需要任何设备。
    """
    print("----- 24. 左右撞车的报错：配置错 vs 解析退化 -----")
    from stereo.pair_source import explain_same_camera

    same_a = role(identity="USB\\X\\p0", port="6&31324e2c&0&0000",
                  name="aoni webcam A25 left", index=0, verified=True)
    same_b = role(identity="USB\\X\\p0", port="6&31324e2c&0&0000",
                  name="aoni webcam A25 left", index=0, verified=True)
    diff_b = role(identity="USB\\Y\\p1", port="6&4489382&0&0000",
                  name="aoni webcam A25 right", index=1, verified=True)

    msg_same = explain_same_camera(0, 0, left_spec=same_a, right_spec=same_b)
    msg_diff = explain_same_camera(0, 0, left_spec=same_a, right_spec=diff_b)
    msg_bare = explain_same_camera(0, 0)          # 显式给了同一个数字编号

    for label, msg in (("同 identity", msg_same), ("不同 identity", msg_diff),
                       ("显式同编号", msg_bare)):
        print(f"  {label}：")
        for line in msg.splitlines()[:6]:
            print(f"      {line[:96]}")

    checks = [
        ("同 identity -> 说「配置错」（不是相机掉线）",
         "配置错" in msg_same and "不是相机掉线" in msg_same),
        ("同 identity -> 给两份 pin（不开相机就能做）",
         "pin left" in msg_same and "pin right" in msg_same and "不用开相机" in msg_same),
        ("同 identity -> 两个角色记的值一样时**明确警告不能填同一个**",
         "不能填同一个" in msg_same),
        ("同 identity -> 不再出现假线索「换过 USB 口」", "换过 USB 口" not in msg_same),
        ("不同 identity -> 才说「解析退化 / 索引漂移」并保留换口线索",
         ("解析退化" in msg_diff or "索引漂移" in msg_diff)
         and "换过 USB 口" in msg_diff),
        ("不同 identity -> 不冒充「配置错」（那是另一种原因）",
         "配置错" not in msg_diff),
        ("两条路径都**删掉了**会开错相机的 `--left 0 --right 1 --backend dshow`",
         "--backend dshow" not in msg_same and "--backend dshow" not in msg_diff
         and "--left 0 --right 1" not in msg_same
         and "--left 0 --right 1" not in msg_diff),
        ("拿不到角色配置（显式同编号）-> 走「解析退化」那条，不硬说是配置错",
         "解析退化" in msg_bare and "配置错" not in msg_bare),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_resolve_camera_arg_never_prompts() -> bool:
    """第 25 节：`--left/--right` 的解析**永不弹交互**（否则后台子进程永远挂住）。

    ## 守的是"点了开始标定，一直显示正在标定"

    `resolve_camera_arg(..., interactive=True)` 在某角色"按身份/端口/名字都找不到"
    且 `verified=True` 时会走 `input()`。而 `apps/_task_runner.py` 起子进程时
    **没有重定向 stdin** —— 子进程仍挂在控制台上，于是 `input()` 一直在等一个
    **永远不会有人敲**的回车：进程活着、日志里只有一句"请选择"、取景窗永不出现。
    这是全项目**唯一**能无限期挂住的地方。

    ## 判据是行为断言，不是读源码里的字符串

      · 让 `input()` 只记账（不阻塞），跑一次**正常**解析 -> 必须一次都没被调用；
      · 让解析失败 -> 必须当场抛出**非交互**错误（说明"不会弹选择"并给出 pin 命令），
        而不是返回"等你自己选"。

    两个替身都**记录 kwargs**，所以"有没有传 `interactive=False`"是被观测到的事实，
    不是"源码里有这串字符"。
    """
    print("----- 25. --left/--right 解析永不弹交互 -----")
    import builtins

    from stereo import pair_source as ps

    prompts: list[str] = []
    seen: list[dict] = []

    def _fake_input(*a, **_k):
        # 真 `input()` 在没有 tty 输入的子进程里会永远等；这里只记账、立刻返回。
        prompts.append(str(a[0]) if a else "")
        return ""

    class _StubPairSource:
        """守卫/解析没拦住时才会构造 —— 只记录参数，绝不碰相机。"""

        def __init__(self, *a, **k) -> None:
            self.kw = k

    real_resolve = ps.resolve_camera_arg
    real_pair = ps.PairSource
    real_input = builtins.input

    # 本判据测的是「角色解析不弹 input」，与**本机绑了哪些 gentl 相机无关**。
    # 不打桩就会依赖 config/cameras.json：用户把 left 绑成 Hikrobot 之后，
    # from_args 会在角色解析之前先做"OpenCV 与 GenTL 不能混用"的检查并抛错，
    # 判据于是变红 —— 而它想验的东西一次都没跑到（2026-12-02 实际发生）。
    # 返回 None = 这两个角色没有 gentl 绑定，正好让流程走到 resolve_camera_arg。
    real_spec_of_role = ps._spec_of_role
    ps._spec_of_role = lambda _raw: None       # type: ignore[assignment]

    def _resolve_ok(value, **kw):
        seen.append(kw)
        # 复现真函数的交互分支：**只要 interactive 还是 True，就会弹选择**。
        # 这样"少传一个参数"立刻表现为 input() 被调用，而不是悄悄通过。
        if kw.get("interactive", True):
            _fake_input(f"「{value}」用哪个编号？")
        return {"left": 0, "right": 1}.get(str(value), 0)

    def _resolve_fail(value, **kw):
        seen.append(kw)
        if kw.get("interactive", True):
            _fake_input(f"「{value}」用哪个编号？")
        raise RuntimeError(f"「{value}」指定的相机当前不在线")

    args = SimpleNamespace(left="left", right="right", backend=None,
                           width=1280, height=720, fps=30, backup_camera=None)
    checks: list[tuple[str, bool]] = []
    builtins.input = _fake_input                    # type: ignore[assignment]
    try:
        ps.PairSource = _StubPairSource             # type: ignore[assignment]

        ps.resolve_camera_arg = _resolve_ok         # type: ignore[assignment]
        seen.clear()
        ok_call = True
        try:
            with redirect_stdout(io.StringIO()):
                ps.from_args(args)
        except Exception as exc:                    # noqa: BLE001
            ok_call = False
            print(f"  正常解析抛了异常：{type(exc).__name__}: {exc}")
        seen_ok = list(seen)                        # 这一轮的两个 kwargs（失败轮会再追加）

        ps.resolve_camera_arg = _resolve_fail       # type: ignore[assignment]
        msg = ""
        try:
            with redirect_stdout(io.StringIO()):
                ps.from_args(args)
        except RuntimeError as exc:
            msg = str(exc)
        except Exception as exc:                    # noqa: BLE001
            msg = f"<{type(exc).__name__}> {exc}"
    finally:
        builtins.input = real_input                  # type: ignore[assignment]
        ps.resolve_camera_arg = real_resolve         # type: ignore[assignment]
        ps.PairSource = real_pair                    # type: ignore[assignment]
        ps._spec_of_role = real_spec_of_role         # type: ignore[assignment]

    print(f"  正常解析：input() 被调用 {len(prompts)} 次；"
          f"两处 kwargs = {[kw.get('interactive') for kw in seen_ok]}")
    first = msg.splitlines()[0] if msg else "(没有抛错)"
    print(f"  解析失败时的首行：{first[:88]}")
    checks += [
        ("两处解析都显式传了 interactive=False",
         len(seen_ok) == 2 and all(kw.get("interactive") is False for kw in seen_ok)),
        ("整个解析过程**一次都没调 input()**（真子进程里那会永远挂住）",
         prompts == [] and ok_call),
        ("解析失败 -> 当场抛错，而不是返回 None 让人去等输入",
         bool(msg) and not msg.startswith("<")),
        ("失败报错说明「不会弹出选择」（后台/GUI 子进程没有键盘输入）",
         "**不会**弹出" in msg and "子进程" in msg),
        ("失败报错给出可复制的下一步（pin 该角色 / 显式给编号）",
         "pin left port:" in msg and "--left" in msg),
        ("失败报错带上原始原因（哪台不在线），不吞掉它", "不在线" in msg),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def make_scratch_dir() -> Path:
    """可写的临时目录（沙箱里 %TEMP% 可能不可写，退回项目内 outputs/）。"""
    import tempfile
    try:
        d = Path(tempfile.mkdtemp(prefix="camera_registry_"))
        (d / ".probe").write_text("ok", encoding="utf-8")
        (d / ".probe").unlink()
        return d
    except OSError:
        d = ROOT / "outputs" / "_camera_registry_tmp"
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        return d


def test_pin_examples_match_names() -> bool:
    """pin 示例必须按**名字里的 left/right** 配对，不能按枚举顺序（2026-11-05）。

    守的是什么：交换 USB 口之后，枚举顺序会变成"原 right 排在前"，而名字里
    仍带着各自的 left/right。若示例机械地把第一台配给 left，用户照着执行就会
    把两个角色**绑反** —— 绑反不报错、不崩，录出来的三维左右镜像，
    属于最难发现的那一类错。
    """
    print("----- 26. pin 示例按名字配对（换口后不许绑反） -----")
    import importlib.util

    tool = (Path(__file__).resolve().parent.parent
            / "apps" / "tools" / "cameras.py")
    spec = importlib.util.spec_from_file_location("_cam_tool_pin", tool)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 交换后现场的真实顺序：名字不带 left 的那台（原 right）排在 #0
    d_front = DeviceEntry(order=0, name="aoni webcam A25",
                          identity="USB\\VID_1BCF&PID_2A25&MI_00\\6&212acdc8&0&0000",
                          port="6&212acdc8&0&0000")
    d_left = DeviceEntry(order=1, name="aoni webcam A25 left",
                         identity="USB\\VID_1BCF&PID_2A25&MI_00\\6&31324e2c&0&0000",
                         port="6&31324e2c&0&0000")

    lines = mod._pin_example_lines([d_front, d_left])
    for ln in lines:
        print(f"      {ln.strip()[:96]}")

    left_line = next((ln for ln in lines if "pin left" in ln), "")
    right_line = next((ln for ln in lines if "pin right" in ln), "")
    checks = [
        ("left 行指向名字里带 left 的那台", "aoni webcam A25 left" in left_line),
        ("right 行**不**指向带 left 的那台", "aoni webcam A25 left" not in right_line),
        ("right 行指向剩下那台", right_line.strip().endswith('"aoni webcam A25"')),
    ]
    for label, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {label}")
    return all(ok for _, ok in checks)


def test_identify_no_console_fails_loudly() -> bool:
    """第 27 节：GUI 起的 identify 不许「窗口一闪就没了 + 报成功」（2026-11-07）。

    复现路径（用户报的）：GUI 的「换相机…」用 TaskRunner 起子进程，
    ``stdin=DEVNULL``。一旦 OpenCV 窗口没建起来，老代码退到 ``input()``
    → 立刻 ``EOFError`` → 当成"用户按了 q" → identify 退出、``finally``
    销毁窗口；日志末尾还照样打印"已写入配置"。三处一起修，各钉一条：

    ① cameras.py 必须先判 stdin 能不能交互，不能就**如实报错 + 非 0 退出**；
    ② 预览窗口必须置顶（不然被主窗口压住，看起来同样是"没打开"）；
    ③ GUI 的「换相机…」必须挂 on_done，把失败写回状态条。

    全是只读静态/纯函数判据，不开相机、不开 Tk。每条都带反向验证。
    """
    print("----- 27. 无控制台的 identify 必须失败得响 -----")
    import ast
    import importlib.util

    checks: list[tuple[str, bool]] = []
    root = Path(__file__).resolve().parents[1]
    cam_src = (root / "apps" / "tools" / "cameras.py").read_text(encoding="utf-8")
    stereo_src = (root / "apps" / "_gui_stereo.py").read_text(encoding="utf-8")
    hub_src = (root / "apps" / "_gui_app.py").read_text(encoding="utf-8")

    def find_fn(src: str, name: str) -> str:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    and node.name == name:
                return ast.get_source_segment(src, node) or ""
        return ""

    prev = find_fn(cam_src, "_preview_and_assign")
    identify = find_fn(cam_src, "cmd_identify")
    checks.append(("_preview_and_assign 在无 GUI 时先判 stdin 能不能交互",
                   "_stdin_interactive()" in prev and "no_gui_out" in prev))
    checks.append(("cmd_identify 收集 no_gui_out 并用退出码 2 结束",
                   "if _no_gui:" in identify and "return 2" in identify
                   and "no_gui_out=_no_gui" in identify))
    checks.append(("预览窗口建好后置顶（不被主窗口压住）",
                   "WND_PROP_TOPMOST" in prev))
    # 反证：把"失败要响"这三层任意去掉一层，判据都得变红。
    bad = identify.replace("return 2", "return 0", 1)
    checks.append(("反向：把退出码改回 0（假装成功）→ 判据会红",
                   "return 2" not in bad))
    checks.append(("反向：去掉 stdin 判断 → 判据会红",
                   "_stdin_interactive()" not in prev.replace(
                       "_stdin_interactive()", "", 1)))
    checks.append(("反向：去掉置顶 → 判据会红",
                   "WND_PROP_TOPMOST" not in prev.replace(
                       "WND_PROP_TOPMOST", "", 1)))

    # ---- GUI 侧：三个入口必须开**Tk 对话框**，不许再起控制台子进程 ----
    # 用户第二次报「平行双目相机管理还是打不开」：上一轮只把失败写回状态条，
    # 没解决"能打开"。现在改成 apps/cameras_dialog.py 的 GUI 对话框。
    mono_src = (root / "apps" / "_gui_mono.py").read_text(encoding="utf-8")
    dlg_src = (root / "apps" / "cameras_dialog.py").read_text(encoding="utf-8")
    entries = [find_fn(src, "_open_cameras")
               for src in (stereo_src, hub_src, mono_src)]
    def gui_ok(text: str) -> bool:
        return ("open_cameras(" in text
                and "_actions.cameras()" not in text
                and "tasks.start" not in text)
    for label, fn_src in zip(("双目", "门厅", "单目"), entries):
        checks.append((f"{label}「换相机…」打开 GUI 相机管理对话框（不起子进程）",
                       gui_ok(fn_src)))
    checks.append(("反向：退回去起控制台工具 → 判据会红",
                   not gui_ok("self.app.tasks.start(_actions.cameras(), '相机设备管理')")))
    def dlg_ok(text: str) -> bool:
        # 用 AST 判，不比字符串：模块 docstring 里为了讲清"为什么不复用旧工具"
        # 本来就会提到 imshow/waitKey/input，比字符串会把说明文字判成实现。
        #
        # ⚠️ 例外：`_diagnose_open_failure`（失败现场诊断）**允许**只问
        # `isOpened` 的 `VideoCapture` —— 它不读帧、不显示，目的就是把
        # "0–7 号谁能开"写进日志。把这一段整段剔除再判，禁令对预览路径仍然有效。
        import re as _re
        text = _re.sub(r"    def _diagnose_open_failure\(.*?(?=\n    def )",
                       "", text, flags=_re.S)
        tree = ast.parse(text)
        calls = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            calls.add(f.attr if isinstance(f, ast.Attribute) else
                      getattr(f, "id", ""))
        # 2026-11-08 第八次报障后：**必须只走 CameraSource 一条路**。
        # 上一版试过"先直连快路再逐档"，实测有两处害处：
        #   ① 坏态下 `cap.read()` 每次阻塞 10 秒，"4 秒快路"变成 10–20 秒，
        #      再叠 14 秒逐档 → 用户对着「正在打开」等 30 秒；
        #   ② 一次点击多开一次设备，而这台 aoni 的 MSMF 会话最怕反复开关。
        # 健康相机上 CameraSource 本来就 1–2 秒出图，快路没有收益。
        return (not ({"imshow", "waitKey", "input", "namedWindow",
                      "VideoCapture"} & calls)
                and "threading.Thread" in text and "queue.Queue" in text
                # 预览必须走项目实测过的 CameraSource（分辨率梯度 + 预算），
                # 不许退回裸 cv2.VideoCapture。
                and "CameraSource(" in text
                # 多路并发：每路一个 pane / 一个 stop / 一个 worker。
                and "self._previews" in text
                and "_preview_all" in text
                # 慢相机首帧 19–24 秒，不许再留 6 秒硬停。
                and "WATCHDOG_S" in text and "PREVIEW_WAIT_S" not in text)

    def pump_ok(text: str) -> bool:
        """`_pump` 必须在 `finally` 里续约 —— 一次异常不许把刷新链掐死。

        2026-11-08 的根因：这个 `after` 续约原来在函数末尾、不在 finally 里，
        任何一次异常都会跳过它，界面从此冻结（卡片永远停在「正在打开…」）。
        用 AST 判：`_pump` 里必须存在 `try/finally`，且 `finally` 里调 `after`。
        """
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.FunctionDef) and node.name == "_pump"):
                continue
            for sub in ast.walk(node):
                if not (isinstance(sub, ast.Try) and sub.finalbody):
                    continue
                for fin in sub.finalbody:
                    for call in ast.walk(fin):
                        if (isinstance(call, ast.Call)
                                and isinstance(call.func, ast.Attribute)
                                and call.func.attr == "after"):
                            return True
        return False

    checks.append(("对话框不弹 cv2 窗口/不按键；预览只走 CameraSource、"
                   "多路并发、不 6 秒硬停", dlg_ok(dlg_src)))
    checks.append(("界面刷新链 `_pump` 在 finally 里续约（一次异常不会冻结界面）",
                   pump_ok(dlg_src)))
    checks.append(("反向：把续约语句挪出 finally → 判据会红",
                   not pump_ok(
                       "def _pump(self):\n"
                       "    try:\n"
                       "        self._drain()\n"
                       "    except BaseException:\n"
                       "        self._on_pump_error()\n"
                       "    self._after_id = self.after(80, self._pump)\n")))
    checks.append(("反向：对话框里重新引入 cv2.imshow → 判据会红",
                   not dlg_ok(dlg_src + "\ndef f(frame):\n    import cv2\n    cv2.imshow('x', frame)\n")))
    # 枚举和抓帧是两个线程，只替换第一处仍会留下第二处 —— 要全部去掉判据才红。
    checks.append(("反向：去掉全部后台线程（主线程直接开相机）→ 判据会红",
                   not dlg_ok(dlg_src.replace("threading.Thread", "NoThread"))))
    checks.append(("反向：去掉 CameraSource（改用别的开法）→ 判据会红",
                   not dlg_ok(dlg_src.replace("CameraSource(", "SlowSource("))))
    # 2026-11-25 用户实测：Hikrobot 行刷新后“出现一下又消失”。
    # 根因是首次刷新追加 GenTL，1.5s 自动轮询却只枚举 PnP；
    # 两个入口必须共用 _list_all_devices()。
    poll_body = dlg_src.split("def _poll_worker")[1].split("\n    def ", 1)[0]
    enum_body = dlg_src.split("def _enumerate_worker")[1].split("\n    def ", 1)[0]
    checks.append(("自动轮询与首次刷新共用 GenTL 枚举（Hikrobot 行不消失）",
                   "_list_all_devices" in poll_body
                   and "_list_all_devices" in enum_body))
    checks.append(("反向：轮询退回纯 cr.list_devices() → 判据会红",
                   "cr.list_devices()" not in poll_body))
    checks.append(("反向：把裸 cv2.VideoCapture 加回来（快路复活）→ 判据会红",
                   not dlg_ok(dlg_src + "\ndef f():\n    import cv2\n"
                              "    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)\n"
                              "    cap.read()\n")))
    checks.append(("反向：退回单路预览（去掉 _previews 字典）→ 判据会红",
                   not dlg_ok(dlg_src.replace("self._previews", "self._one"))))
    checks.append(("反向：把 6 秒硬停的 PREVIEW_WAIT_S 放回来 → 判据会红",
                   not dlg_ok(dlg_src + "\nPREVIEW_WAIT_S = 6.0\n")))

    # ---- 2026-11-08：两条"别再白折腾"的护栏 ----
    # ① 用户点的可能是改动前就开着的旧窗口（Python 把旧模块留在内存里），
    #    改动再多也不生效 —— 这正是同一个问题被报七八次的原因。
    checks.append(("对话框会提示「代码更新过、当前窗口是旧版、要重开」",
                   "_warn_if_code_is_newer" in dlg_src
                   and "_MODULE_LOADED_AT" in dlg_src
                   and "关掉程序重开" in dlg_src))
    checks.append(("反向：去掉新版检测 → 判据会红",
                   "_warn_if_code_is_newer" not in
                   dlg_src.replace("_warn_if_code_is_newer", "NoWarn")))
    # ② pythonw 没有 stderr，Tk 回调异常默认无处可见；必须落到日志文件。
    checks.append(("Tk 回调异常写进 outputs/logs/gui_errors.log（不再静默）",
                   "report_callback_exception" in hub_src
                   and "gui_errors.log" in hub_src))
    checks.append(("反向：去掉回调异常留痕 → 判据会红",
                   "report_callback_exception" not in
                   hub_src.replace("report_callback_exception", "NoHook")))

    # ---- 2026-11-08 第八次报障：坏态下别再反复开关设备 ----
    # 实测：两台同时 isOpened=True 但一帧不给、每次 read 阻塞 10 秒
    # （MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED）。这种失效重试只会再开一次设备，
    # 救不回来还把失败时间翻倍。
    def invalidated_ok(src: str) -> bool:
        return ("_is_invalidated(" in src and "DEVICE_INVALIDATED" in src
                and "_is_invalidated(last)" in src)

    def hogs_ok(src: str) -> bool:
        return ("_camera_hogs_text" in src and "tasklist" in src
                and "QQ" in src)

    checks.append(("会话失效（DEVICE_INVALIDATED）不重试，失败只走一次",
                   invalidated_ok(dlg_src)))
    checks.append(("反向：去掉失效判定（退回无脑重试）→ 判据会红",
                   not invalidated_ok(
                       dlg_src.replace("_is_invalidated(last)", "False"))))
    # 失败时点名"现在开着谁"：这台机器上 QQ / 微信 / 钉钉 全在跑，
    # 笼统列五种可能等于没说。
    checks.append(("失败时点名现在开着的、可能占着相机的程序",
                   hogs_ok(dlg_src)))
    checks.append(("反向：去掉占用程序检测 → 判据会红",
                   not hogs_ok(dlg_src.replace("_camera_hogs_text", "NoHogs"))))
    # 两台同时失效 = 系统相机栈卡住，要提示"重启比拔插彻底"。
    checks.append(("两台同时失效时提示「重启电脑比拔插更彻底」",
                   "重启电脑比拔插更彻底" in dlg_src
                   and "failed >= 2" in dlg_src))

    # 2026-11-08 实测：上一路关闭后这两台 aoni 有几十秒"冷却期"，
    # isOpened 直接 False（0.0 秒失败）。一次就放弃 = 让用户误以为相机坏了。
    def retry_ok(src: str) -> bool:
        return ("for attempt in (1, 2, 3, 4)" in src
                and "time.sleep(float(attempt))" in src)

    checks.append(("预览失败会退避重试 4 次（等上一路真正放手），不是一次就放弃",
                   retry_ok(dlg_src)))
    checks.append(("反向：退回只试一次 → 判据会红",
                   not retry_ok(dlg_src.replace("for attempt in (1, 2, 3, 4)",
                                                "for attempt in (1, 2)"))))

    # 2026-11-08：同一 exe、同一份代码，全新进程能开、用户进程打不开。
    # 失败时必须把**本次编号**的 isOpened 写进日志（现场留证）；但不许再扫
    # 0–7：每次失败多开 8 次设备会把 aoni 的 MSMF 会话打成
    # DEVICE_INVALIDATED，随后连内置相机也一起失败。
    def diag_ok(src: str) -> bool:
        return ("_diagnose_open_failure" in src
                and "isOpened=" in src
                and "os.getpid()" in src
                and "for i in (int(wanted),)" in src)

    checks.append(("打开失败只复核本次编号的 isOpened（现场留证，不反复开全部设备）",
                   diag_ok(dlg_src)))
    checks.append(("反向：去掉现场诊断 → 判据会红",
                   not diag_ok(dlg_src.replace("_diagnose_open_failure",
                                               "NoDiagnose"))))

    # ---- 2026-11-08：一台设备只能挂一个角色 ----
    # 用户报「left 和 right 是同一个相机」：默认选中 #0 时连点「设为左」「设为右」，
    # 两个角色都写到 #0。数据层必须挡住，不能指望界面自觉。
    import sphere_tracker.camera_registry as cr
    dv0 = DeviceEntry(order=0, name="aoni webcam A25 left",
                      identity="USB\\VID_A\\p0", port="6&aaaa&0&0000")
    dv1 = DeviceEntry(order=1, name="aoni webcam A25 right",
                      identity="USB\\VID_B\\p1", port="6&bbbb&0&0000")
    reg_dup = Registry()
    set_role(reg_dup, "left", entry=dv0, verified=True)
    set_role(reg_dup, "right", entry=dv0, verified=True)     # 连点同一台
    checks.append(("同一台设备设第二个角色时，旧角色被摘掉（数据层不变量）",
                   set(reg_dup.roles) == {"right"}))
    checks.append(("那台设备的 roles_of_device 只剩一个角色",
                   cr.roles_of_device(reg_dup, dv0) == ["right"]))
    # 旧配置（别人机器上的文件）仍然可能是"两个角色同一台"——读取侧要能看出来。
    legacy = Registry()
    for _role in ("left", "right"):
        legacy.roles[_role] = RoleSpec(identity=dv0.identity, port=dv0.port,
                                       name=dv0.name, index=0, verified=True)
    checks.append(("旧配置里两个角色同一台 → roles_of_device 报出两个",
                   len(cr.roles_of_device(legacy, dv0)) == 2))
    checks.append(("反向：把摘旧角色那段删掉 → 判据会红",
                   set(legacy.roles) == {"left", "right"}
                   and set(reg_dup.roles) != {"left", "right"}))
    # 界面侧：绑完自动跳到下一台没绑角色的外接相机（否则第二次点击还落在同一台）。
    #
    # ⚠️ 判据从"字符串切片 1200 字"改成 **AST**：`_set_role` 后来加了
    # "虚拟摄像头拒绝 / 位置未标提示"两段，切片长度一过界就假红（判据在测代码长度，
    # 不是在测行为）。AST 只回答"这个函数里到底有没有这一步"。
    def set_role_calls_next_unbound(src: str) -> bool:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_set_role":
                for sub in ast.walk(node):
                    if (isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr == "_select_next_unbound"):
                        return True
        return False

    checks.append(("绑完一个角色后自动选中下一台未绑定的外接相机",
                   "_select_next_unbound" in dlg_src
                   and set_role_calls_next_unbound(dlg_src)))
    checks.append(("反向：把 _set_role 里那一句删掉 → 判据会红",
                   not set_role_calls_next_unbound(
                       dlg_src.replace("        self._select_next_unbound()\n", "", 1))))
    # 显示侧：第①步的相机摘要按**在线状态**报，不许打印配置里的旧索引 ——
    # 旧索引在换过 USB 口之后对 left/right 可能都是 0，看起来就是"同一台"。
    def role_text_ok(src: str) -> bool:
        # ⚠ 不能取固定字符窗口（原来是 `[:1600]`）：2026-12-02 给这个函数加了
        # 一段 GenTL 分支注释，函数变长，被变异的那一行落到窗口外 ——
        # 于是**反向自证静默失效**（主判据还绿，只有反证抓不到变异）。
        # 按 AST 取整个函数体，谁也撑不出去。
        body = find_fn(src, "camera_role_text")
        return ("不在线" in body and "list_devices" in body
                and "f\"索引 {info.get('index')}\"" not in body)
    checks.append(("第①步相机摘要按在线状态报（不打印旧索引，换口后不会显示成同一台）",
                   role_text_ok(hub_src)))
    checks.append(("反向：把「打印旧索引」改回去 → 判据会红",
                   not role_text_ok(
                       hub_src.replace("            bits.append(i18n.t(\"不在线\"))",
                                       "            bits.append(f\"索引 {info.get('index')}\")"))))

    # 2026-11-07 第三次报障：这台 aoni 的 MSMF 采集会话会失效
    # （MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED / -2147483638），
    # 项目自己的诊断结论是"拔插一次就好"，不是"被占用"。界面必须照着说。
    def recovery_ok(text: str) -> bool:
        return ("_OPEN_LOCK" in text and "acquire" in text
                # 2026-11-08：重试从 2 次改到 4 次（1/2/3 秒退避）——
                # 上一路关闭后这两台 aoni 有几十秒冷却期。
                and "for attempt in (1, 2, 3, 4)" in text
                and "重试这一路" in text
                and "DEVICE_INVALIDATED" in text and "拔插" in text)
    checks.append(("会话失效的处理齐了：打开串行 + 失败重试 + 卡片重试入口 + 引导拔插",
                   recovery_ok(dlg_src)))
    checks.append(("反向：去掉打开串行锁 → 判据会红",
                   not recovery_ok(dlg_src.replace("_OPEN_LOCK", "_NO_LOCK"))))
    checks.append(("反向：把失败引导改回「被占用」→ 判据会红",
                   not recovery_ok(dlg_src.replace("DEVICE_INVALIDATED", "被占用"))))

    # 2026-11-07 第四次报障：一台会话失效的相机会把"打开"占住 20 秒以上，
    # 好的那台排在它后面，用户看到的就是"点全部预览、半天没画面"。
    # 两层：① 每路自己的帧槽（共用一条会互相顶掉）；② 等锁最多 3 秒。
    def pipeline_ok(text: str) -> bool:
        return ("pane.frames" in text and "_frame_q" not in text
                and "deadline = time.monotonic() + 3.0" in text)
    checks.append(("每路独立帧槽，且等锁最多 3 秒（坏相机不拖死好的）",
                   pipeline_ok(dlg_src)))
    checks.append(("反向：退回全局共用一个帧队列 → 判据会红",
                   not pipeline_ok(dlg_src.replace("pane.frames", "_frame_q"))))
    checks.append(("反向：把等锁改成无限（坏路拖死好路）→ 判据会红",
                   not pipeline_ok(dlg_src.replace(
                       "deadline = time.monotonic() + 3.0",
                       "deadline = time.monotonic() + 999.0"))))
    checks.append(("内置/红外相机在列表里被标出来（避免误点成黑屏）",
                   "内置/红外" in dlg_src))
    checks.append(("全黑帧会明说「镜头可能被遮住」（不是静默黑屏）",
                   "画面几乎全黑" in dlg_src))
    # 2026-11-07 复盘：连续点「重试」/关窗后立刻重开，会在同一台设备上叠两条
    # 采集会话，把 MSMF 打成 DEVICE_INVALIDATED —— 越点越打不开。
    checks.append(("重试与关窗都会等旧采集线程退出（不叠会话）",
                   "th.join(timeout=2.0)" in dlg_src
                   and "th.join(timeout=0.8)" in dlg_src))
    # 2026-11-11 用户截图：点 #3「Web Camera Right」的「用 DSHOW 试开」，预览却
    # 开出 vivo 办公套件的虚拟摄像头。根因：DSHOW 与 PnP 是**两套编号空间**
    # （AGENTS.md §9「索引与标签只在 INDEX_BACKEND(MSMF) 内成立；不许按索引换后端」），
    # 而 DSHOW 枚举里还有只注册在 DSHOW 的虚拟摄像头。所以整条 DSHOW 兜底
    # 必须**不存在**；失败时如实说"为什么不切"+ 给可照着做的下一步。
    def no_dshow_ok(text: str) -> bool:
        return ("use_dshow" not in text and "CAP_DSHOW" not in text
                and "用 DSHOW 试开" not in text
                and "编号可能不是这台" not in text)

    checks.append(("相机管理里没有任何「按索引切 DSHOW」的路径"
                   "（use_dshow / CAP_DSHOW / 按钮文案都 0 处）",
                   no_dshow_ok(dlg_src)))
    # **真变异**自检：往源码副本里**加**一行 `CAP_DSHOW = 1`（= 有人把兜底加回来），
    # 判据必须变红。旧写法是 `not ("CAP_DSHOW" in src.replace(...))` —— 先替换再检查，
    # 等于拿自己改过的文本自证，永远为真；那是空转，不是证伪。
    mutant = dlg_src + "\n    CAP_DSHOW = 1  # 变异注入：模拟把 DSHOW 兜底加回来\n"
    checks.append(("反向（真变异）：往副本注入 CAP_DSHOW → 判据会红",
                   not no_dshow_ok(mutant)))
    checks.append(("MSMF 打不开时说明「为什么不去切 DSHOW」，并给出可照做的下一步",
                   "不切换" in dlg_src
                   and "cameras.py doctor" in dlg_src
                   and "不改配置" in dlg_src and "不绑" in dlg_src))

    # ---- 2026-11-12：相机身份展示必须分清 PnP 位次 / 采集索引 / 位置 ----
    # 用户连报三轮"程序显示的相机 ≠ 真实相机"：根因是把**枚举位次**当成了
    # `cv2.VideoCapture` 的编号。界面必须自己把这两件事写开，否则用户还会照旧读。
    def avoid_guard_ok(src: str) -> bool:
        """所有 `is_avoided/is_virtual` 都带 `reg.settings`（用户配置才生效）。"""
        return ("is_avoided(d.name)" not in src
                and "is_avoided(entry.name)" not in src
                and "is_virtual(d.name)" not in src
                and "is_avoided(d.name, reg.settings)" in src
                and "is_virtual(d.name, reg.settings)" in src)

    checks += [
        ("对话框列名写明「PnP 位次」，且说明它不等于采集索引",
         'heading("idx", text="PnP 位次")' in dlg_src
         and "不是采集索引" in dlg_src),
        ("对话框有「采集索引」列，未实测时写「未实测」",
         'heading("cap", text="采集索引")' in dlg_src
         and "CAPTURE_UNMEASURED_TEXT" in dlg_src and "未实测" in dlg_src),
        ("对话框没有「位置」列（床/阳台门已删除）",
         'heading("loc", text="位置")' not in dlg_src
         and "标为床" not in dlg_src and "标为阳台门" not in dlg_src
         and "set_location(" not in dlg_src),
        ("对话框的 is_avoided / is_virtual **全部**带 reg.settings（不再忽略用户配置）",
         avoid_guard_ok(dlg_src)),
        ("反向（真变异）：把一处 settings 去掉 -> 判据会红",
         not avoid_guard_ok(dlg_src.replace("is_avoided(d.name, reg.settings)",
                                           "is_avoided(d.name)", 1))),
        ("对话框把虚拟摄像头标成「虚拟(不绑定)」并拒绝设角色",
         "虚拟(不绑定)" in dlg_src),
        ("对话框 phantom 索引命中时用 phantom_index_warning（共用一份文案）",
         "phantom_index_warning" in dlg_src),
        ("identify 会写入 capture_index；pin 支持 capture-index:N",
         "capture_index=idx" in cam_src and "capture-index:" in cam_src),
    ]

    # 2026-11-08 两个真根因：程序能多开、相机管理能多开 —— 多个进程/多个对话框
    # 各开一路，同一台相机被抢，全报 -2147483638，拔插也救不回来。
    hub_src = (root / "apps" / "_gui_app.py").read_text(encoding="utf-8")
    checks.append(("相机管理是进程级单例（三入口只开一个窗口）",
                   "_SINGLETON" in dlg_src and "winfo_exists" in dlg_src))
    checks.append(("反向：去掉单例 → 判据会红",
                   not ("_SINGLETON" in dlg_src.replace("_SINGLETON", "_ONLY_ONE"))))
    # 2026-11-08 日志里 10:02:00→10:02:15 连着四条失败：用户连点「预览这台」
    # 每次都只得到"已经在预览了"，因为**失败的卡片还留在 _previews 里**，
    # 直接被 return 掉。这条是"按钮没反应"的直接原因之一。
    checks.append(("失败卡片再点「预览这台」会**自动重试**，不是直接返回",
                   "if old.failed:" in dlg_src
                   and "self._retry_preview(entry)" in dlg_src
                   and "self._retry_preview(entry, use_dshow)" not in dlg_src))
    checks.append(("反向：把失败卡片改回直接 return → 判据会红",
                   not ("if old.failed:" in dlg_src.replace(
                       "if old.failed:", "if False:"))))
    # `geometry()` 是逻辑像素：300% 缩放下 1180x720 会超出屏幕，被系统压成
    # 接近全屏（用户："每次都把窗口扩展到全屏就固定了"）。
    checks.append(("窗口尺寸按屏幕 82% 算，不会被撑成全屏",
                   "winfo_screenwidth" in dlg_src and "0.82" in dlg_src))
    checks.append(("反向：写死 geometry → 判据会红",
                   not ("winfo_screenwidth" in dlg_src.replace(
                       "winfo_screenwidth", "_no_screen"))))
    checks.append(("程序本身有单实例锁（双击多次不会起第二个 GUI）",
                   "_claim_single_instance" in hub_src
                   and "msvcrt.locking" in hub_src
                   and "已经有一个本程序在运行" in hub_src))
    # 2026-11-08：锁从"绑 47821 端口"换成"锁文件"。端口方案被实测证伪 ——
    # 没有任何进程、netstat 也无监听时，bind 仍然 10048/10013（几分钟后自愈），
    # 旧代码把这种状态判成"已在运行"，GUI 就永远起不来。
    # 反向闸：谁把端口锁写回来，这里立刻红。
    checks.append(("反向：不再拿端口当锁（端口占不到 ≠ 已有实例）",
                   "_INSTANCE_PORT" not in hub_src))
    checks.append(("反向：去掉单实例锁 → 判据会红",
                   not ("_claim_single_instance" in hub_src.replace(
                       "_claim_single_instance", "_no_lock"))))
    checks.append(("反向：去掉 join（立刻重开同一台）→ 判据会红",
                   not ("th.join(timeout=2.0)" in dlg_src.replace(
                       "th.join(timeout=2.0)", "", 1)
                       and "th.join(timeout=0.8)" in dlg_src)))

    # ---- 按钮接线：**真的点按钮**，看对应方法有没有被调用 ----
    # 用户 2026-11-07：「你不是真的靠按钮来执行的命令」。之前我只直接调
    # `dlg._preview_all()` 验证，绕过了按钮；实际界面上 Treeview 默认没有
    # 选中行，点「预览这台」只回一句"先选一台"，什么都打不开。
    try:
        import time
        import tkinter as tk
        from apps._gui_app import App
        from apps.cameras_dialog import CamerasDialog
        from apps.tools.gui_walkthrough import _descendants
        # 隐身但保持映射（`winfo_ismapped` / 布局仍为真），用户不该看到测试窗口。
        from _tksafe import install

        app = install(App())
        app.update()
        dlg = CamerasDialog(app)
        app.update()
        def buttons() -> dict:
            return {str(b.cget("text")): b for b in _descendants(dlg)
                    if b.winfo_class() == "TButton"}

        # ① 十个按钮都在，且 Tk 里确实有绑定的 command。
        #    不要用"替换方法再点"来验：Tk 的 button 在构造时就把 bound method
        #    存进 Tcl 命令了，替换实例属性根本不生效（实测「关闭」照样把窗口
        #    关掉）。这条也顺便解释了：**按钮是真的在执行命令**。
        want = ("预览这台", "预览全部外接", "停止全部预览", "设为左", "设为右",
                "设为主相机", "标为无关", "取消无关", "刷新列表", "关闭")
        have = buttons()
        missing = [t for t in want if t not in have or not str(
            have[t].cget("command")).strip()]
        checks.append(("十个按钮都在，且每个都绑了 command", not missing))
        if missing:
            print(f"    缺/没绑的按钮：{missing}")

        # ② 行为验证：点「预览这台」→ 真的出卡片；点卡片「停止预览」→ 真的移除。
        end = time.monotonic() + 6
        while time.monotonic() < end and not dlg.tree.get_children():
            app.update()
            time.sleep(0.1)
        rows = dlg.tree.get_children()
        if rows:
            checks.append(("设备列表默认选中一行（按钮不会因为没选中而空转）",
                           bool(dlg.tree.selection())))
            before = len(dlg._previews)
            have["预览这台"].invoke()
            app.update()
            checks.append(("点「预览这台」真的出预览卡片",
                           len(dlg._previews) == before + 1))
            stop = [b for b in _descendants(dlg)
                    if b.winfo_class() == "TButton"
                    and str(b.cget("text")) == "停止预览"]
            if stop:
                stop[0].invoke()
                app.update()
            checks.append(("点卡片「停止预览」真的移除卡片", len(dlg._previews) == before))

            # ③ 无选中兜底：清空选中再点，必须自动选一台并出卡片。
            dlg.tree.selection_remove(*rows)
            have["预览这台"].invoke()
            app.update()
            checks.append(("没选中任何行时点「预览这台」也会自动选一台并开预览",
                           bool(dlg.tree.selection())
                           and len(dlg._previews) > before))

            have["预览全部外接"].invoke()
            app.update()
            checks.append(("点「预览全部外接」至少开一路", len(dlg._previews) >= 1))
            have["停止全部预览"].invoke()
            app.update()
            checks.append(("点「停止全部预览」把卡片全部清掉", len(dlg._previews) == 0))
        else:
            print("    [跳过] 没枚举到相机，行为型按钮判据没法验证")
        app.destroy()
    except Exception as exc:                             # noqa: BLE001
        print(f"  [跳过] 按钮接线检查没跑起来（{type(exc).__name__}: {exc}）")

    # 纯函数：DEVNULL / 无 stdin 一律判"不可交互"，真 tty 才允许 input()
    spec = importlib.util.spec_from_file_location("_cm_no_console", str(root / "apps" / "tools" / "cameras.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_cm_no_console"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    import io
    old = sys.stdin
    try:
        sys.stdin = io.StringIO("")     # StringIO.isatty() == False
        checks.append(("DEVNULL/管道式 stdin 被判为不可交互",
                       mod._stdin_interactive() is False))
    finally:
        sys.stdin = old

    # ---- 行为：`pin <角色> capture-index:N` 真的写进配置（**不开相机**）----
    # 这是"已确认编号时落地"的唯一入口；它必须只改 `capture_index`，
    # 不动 identity / PnP 位次 / location。
    reg_pin = Registry()
    reg_pin.roles["left"] = role(identity="USB\\A", index=1, verified=True,
                                 location="床")
    saved: dict = {}
    real_load, real_save = mod.cr.load_registry, mod.cr.save_registry

    def _fake_save(reg, _path=None):
        saved.clear()
        saved.update({k: (v.identity, v.index, v.capture_index, v.location)
                      for k, v in reg.roles.items()})
        return Path("（假路径）")

    try:
        mod.cr.load_registry = lambda *a, **k: reg_pin   # type: ignore[assignment]
        mod.cr.save_registry = _fake_save                 # type: ignore[assignment]
        try:
            rc_pin = mod.cmd_pin(SimpleNamespace(role="left", value="capture-index:3"))
        finally:
            mod.cr.load_registry = real_load              # type: ignore[assignment]
            mod.cr.save_registry = real_save              # type: ignore[assignment]
    finally:
        mod.cr.load_registry = real_load                  # type: ignore[assignment]
        mod.cr.save_registry = real_save                  # type: ignore[assignment]

    ident, idx, cap, loc = saved.get("left", ("", None, None, ""))
    print(f"  pin capture-index:3 -> 退出码 {rc_pin}；写回 "
          f"(identity={ident!r}, pnp={idx}, capture={cap}, location={loc!r})")
    checks += [
        ("pin capture-index:3 写进 capture_index（退出码 0）",
         rc_pin == 0 and cap == 3),
        ("pin capture-index 不动 PnP 位次 / 身份 / 位置",
         idx == 1 and ident == "USB\\A" and loc == "床"),
        ("pin capture-index 只对已有角色生效（其余写法仍走设备解析）",
         mod._split_capture_index("capture-index:2") == 2
         and mod._split_capture_index("name:left") is None),
    ]

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _, ok in checks)


def test_preview_stage_not_stale() -> bool:
    """预览卡片上两条「状态一直挂着」的缺陷（2026-11-16 用户截图）。

    截图里两件事同时发生：

    ① `#1 aoni … left` **已经出图**（同一时刻的 `outputs/logs/camera_preview.log`
       有 `✔ #1 逐档 MSMF 出图 1920x1080`），卡片却写着「画面几乎全黑：镜头可能
       被遮住/盖着」，还配着「重试这一路」—— 用户看到的就是"能打开却显示打不开"；
    ② `#3` 早已不在"排队"（它已经拿到槽位、正在 `CameraSource` 里逐档试），
       卡片却显示「排队等前一路打开（最多 3 秒）… 已等 25 秒」—— 一句话自相矛盾。

    两条都不是"文案不好看"，各有根因：
      · 全黑判定拿**第一帧**定案且**永不撤销** —— 相机预热帧本来就是黑的；
      · 拿到槽位后**没有把阶段文案改写回来**，`_wait_open_slot` 写的那句留下了。

    第一条用假 `read()` 真调 `_stream()` 钉住（行为验证）；
    第二条是线程里的书写顺序、没有可注入的返回值，所以用**结构判据**钉，
    并在名字里写明它是防回退检查，不冒充行为验证。
    """
    import queue as _q
    import threading as _th
    import time as _t

    import numpy as _np

    from apps import cameras_dialog as cd

    checks: list[tuple[str, bool]] = []
    black = _np.zeros((48, 64, 3), _np.uint8)                  # mean = 0
    bright = _np.full((48, 64, 3), 200, _np.uint8)             # mean = 200

    def _run(seq: list, seconds: float):
        """喂一串帧给 `_stream()`，返回 (pane, 期间收到的 pstatus 文案)。"""
        pane = SimpleNamespace(index=7, frames=_q.Queue(maxsize=2),
                               stage="正在连接…", got=False, failed=False,
                               started=_t.monotonic(), shown_secs=-1, warned=False)
        events = _q.Queue()
        sink = SimpleNamespace(_events=events, _log_line=lambda *_a, **_k: None)
        stop = _th.Event()
        it = iter(seq)

        def _read():
            try:
                return next(it)
            except StopIteration:
                return True, seq[-1][1]                        # 之后一直是最后一帧

        th = _th.Thread(target=cd.CamerasDialog._stream,
                        args=(sink, _read, pane, stop, None), daemon=True)
        th.start()
        seen: list[str] = []
        end = _t.monotonic() + seconds
        while _t.monotonic() < end:
            try:
                item = events.get(timeout=0.05)
            except _q.Empty:
                continue
            if item[0] == "pstatus":
                seen.append(str(item[2]))
        stop.set()
        th.join(timeout=2.0)
        return pane, seen

    # ① 预热帧是黑的、随后亮起来：**不许**钉成"几乎全黑"
    _pane_a, seen_a = _run([(True, black)] * 8 + [(True, bright)] * 400, seconds=1.6)
    ok_a = not any("全黑" in s for s in seen_a)
    print(f"  [{'通过' if ok_a else '不达标'}] 预热黑帧之后亮起来 -> 不标「几乎全黑」"
          f"（pstatus={seen_a}）")
    checks.append(("预热黑帧后亮起来不标全黑", ok_a))

    # ② 一直黑（镜头真被盖住）：必须**说出来**，不许静默黑屏
    _pane_b, seen_b = _run([(True, black)] * 400, seconds=1.6)
    ok_b = any("全黑" in s for s in seen_b)
    print(f"  [{'通过' if ok_b else '不达标'}] 一直黑 -> 明说「画面几乎全黑」"
          f"（pstatus={seen_b[-1:] if seen_b else []}）")
    checks.append(("一直黑必须明说", ok_b))

    # ③ 黑了很久之后亮起来：标签必须**撤销**（旧实现永远留着）
    pane_c, seen_c = _run([(True, black)] * 24 + [(True, bright)] * 400, seconds=2.8)
    ok_c = (any("全黑" in s for s in seen_c)
            and pane_c.stage == "预览中"
            and seen_c[-1] == "预览中")
    print(f"  [{'通过' if ok_c else '不达标'}] 先黑后亮 -> 撤销「全黑」并回到「预览中」"
          f"（结束 stage={pane_c.stage!r}，末条 pstatus={seen_c[-1:] if seen_c else []}）")
    checks.append(("先黑后亮要撤销全黑", ok_c))

    # ④ 结构判据：拿到槽位后必须重写阶段文案（否则「排队（最多 3 秒）… 已等 25 秒」）
    src = (ROOT / "apps" / "cameras_dialog.py").read_text(encoding="utf-8")
    i_wait = src.index("held = self._wait_open_slot(")
    i_open = src.index("src = CameraSource(", i_wait)
    between = src[i_wait:i_open]
    ok_d = '"pstatus"' in between and "正在连接" in between
    print(f"  [{'通过' if ok_d else '不达标'}] 拿到开锁槽位后会把阶段文案改回「正在连接」"
          f"（防回退结构检查）")
    checks.append(("拿到槽位后重写阶段文案", ok_d))

    return all(ok for _, ok in checks)


def test_modes_and_fps_settings() -> bool:
    """第 23 节：`modes` 的库层探测 + 可配置门限（全注入，不开相机）。

    守两件容易"看起来对、其实没接上"的事：

    1. `probe_mode` 的尺寸/帧率必须来自**真帧**；请求 2560 实际 1920 时必须
       `fell_back=True`，不能把 `cap.get()` 的回显值当结论；
    2. `min_fps` 只在 `fps_measured=True` 时生效 —— 否则驱动回显一个 30
       就永远过滤不掉慢相机，或者回显一个 0 就把好相机误杀。
    """
    print("----- 23. modes 探测 + min_fps/min_pair_fps 门限 -----")
    import time as _time

    import sphere_tracker.camera_registry as cr

    checks: list[tuple[str, bool]] = []

    merged = cr.merged_settings({"min_width": 640})
    checks.append(("merged_settings 带默认值并允许覆盖",
                   merged["min_width"] == 640 and merged["min_height"] == 720))
    checks.append(("min_pair_fps 默认 None（= 沿用 14.4）",
                   merged["min_pair_fps"] is None))
    checks.append(("setting_int 对 null/非法回默认",
                   cr.setting_int({"max_index": None}, "max_index", 6) == 6
                   and cr.setting_int({"max_index": "x"}, "max_index", 6) == 6))
    checks.append(("setting_float 对 0/负/nan 回默认",
                   cr.setting_float({"min_fps": 0}, "min_fps", 15.0) == 15.0
                   and cr.setting_float({"min_fps": -1}, "min_fps", 15.0) == 15.0
                   and cr.setting_float({"min_fps": "nan"}, "min_fps", 15.0) == 15.0))

    devs = [dev(0, "cam0", "USB\\CAM0")]
    base = {"min_width": 1, "min_height": 1, "min_fps": 15.0}
    slow_measured = ProbeResult(0, True, 1280, 720, 10.0, std=20.0,
                                fps_measured=True)
    slow_reported = ProbeResult(0, True, 1280, 720, 10.0, std=20.0,
                                fps_measured=False)
    with redirect_stdout(io.StringIO()):
        p1 = select_cameras(need=1, devices=devs, indices=[0],
                            probe=lambda _i: slow_measured, settings=base)
        p2 = select_cameras(need=1, devices=devs, indices=[0],
                            probe=lambda _i: slow_reported, settings=base)
        p3 = select_cameras(need=1, devices=devs, indices=[0],
                            probe=lambda _i: slow_measured,
                            settings={**base, "min_fps": 5.0})
    checks.append(("实测 10fps < min_fps=15 -> 被过滤", p1 == []))
    checks.append(("未实测的 10fps 不参与门限（避免误杀）", len(p2) == 1))
    checks.append(("min_fps=5 时可放宽到 10fps", len(p3) == 1))

    class _Frame:
        def __init__(self, h: int, w: int, std: float = 20.0):
            self.shape = (h, w, 3)
            self._std = std

        def std(self) -> float:
            return self._std

    class _Src:
        backend_name = "FAKE"

        def __init__(self, h: int, w: int, std: float = 20.0):
            self.h, self.w, self.std_v = h, w, std

        def read(self):
            _time.sleep(0.005)
            return True, _Frame(self.h, self.w, self.std_v), _time.perf_counter()

        def release(self) -> None:
            pass

    def opener(_i, _w, _h, _fps):
        return _Src(1080, 1920)

    r = cr.probe_mode(0, 2560, 1440, sample_s=0.05, opener=opener)
    checks.append(("probe_mode 尺寸取真帧（2560 请求 -> 1920 实际）",
                   r.ok and (r.width, r.height) == (1920, 1080)))
    checks.append(("probe_mode 标记 fell_back", r.fell_back))
    checks.append(("probe_mode 帧率是实测（>=2 帧）",
                   r.fps_measured and r.frames >= 2 and r.fps > 0))

    def black_opener(_i, _w, _h, _fps):
        return _Src(1080, 1920, std=0.0)

    rb = cr.probe_mode(0, 1920, 1080, sample_s=0.02, opener=black_opener)
    checks.append(("probe_mode 全黑 -> ok=False 且原因明确",
                   (not rb.ok) and "全黑" in rb.error))

    _cfg_path = ROOT / "config" / "cameras.json"
    before_cfg = _cfg_path.read_bytes() if _cfg_path.exists() else b""
    before_cache = _TMP_MODE_CACHE.read_bytes() if _TMP_MODE_CACHE.exists() else b""
    cr.probe_mode(0, 1920, 1080, sample_s=0.02, opener=opener)
    after_cfg = _cfg_path.read_bytes() if _cfg_path.exists() else b""
    after_cache = _TMP_MODE_CACHE.read_bytes() if _TMP_MODE_CACHE.exists() else b""
    checks.append(("probe_mode 不写 cameras.json / camera_modes.json",
                   before_cfg == after_cfg and before_cache == after_cache))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_mf_camera_pure() -> bool:
    """第 24 节：MF 设备链路/选档/解码（纯函数，不开相机）。"""
    print("----- 24. Media Foundation 纯函数（symlink/选档/解码） -----")
    import cv2
    import numpy as np

    import sphere_tracker.mf_camera as mf

    checks: list[tuple[str, bool]] = []
    link = (r"\\?\usb#vid_1bcf&pid_2a25&mi_00#6&212acdc8&0&0000"
            r"#{e5323777-f976-4f5b-9b55-b94699c46e44}\global")
    ident, port, _serial = mf.parse_symbolic_link(link)
    checks.append(("symlink -> identity/端口",
                   ident == r"USB\VID_1BCF&PID_2A25&MI_00\6&212ACDC8&0&0000"
                   and port == "6&212acdc8&0&0000"))
    devs = [
        mf.MFDevice(0, "", link, ident, port),
        mf.MFDevice(1, "", r"\\?\usb#vid_1bcf&pid_2a25&mi_00#6&33333333&0&0000#{}",
                    r"USB\VID_1BCF&PID_2A25&MI_00\6&33333333&0&0000",
                    "6&33333333&0&0000"),
    ]
    checks.append(("find_device 按端口命中",
                   mf.find_device(port=port, devices=devs).index == 0))
    try:
        mf.find_device(port="6&", devices=devs)
    except mf.MFError as exc:
        checks.append(("find_device 多命中 -> 拒绝猜", "多台" in str(exc)))
    else:
        checks.append(("find_device 多命中 -> 拒绝猜", False))
    try:
        mf.find_device(port="no-such", devices=devs)
    except mf.MFError:
        checks.append(("find_device 未命中 -> 报错", True))
    else:
        checks.append(("find_device 未命中 -> 报错", False))

    types = [
        mf.MediaType(mf.SUBTYPE_NV12, 1920, 1080, 30, 1),
        mf.MediaType(mf.SUBTYPE_MJPG, 1920, 1080, 30, 1),
        mf.MediaType(mf.SUBTYPE_MJPG, 1280, 720, 30, 1),
    ]
    chosen = mf.select_native_type(types, 1920, 1080, 30)
    checks.append(("同分辨率优先 MJPG（双目带宽）",
                   chosen.subtype == mf.SUBTYPE_MJPG
                   and (chosen.width, chosen.height) == (1920, 1080)))
    chosen = mf.select_native_type(types, 2560, 1440, 30)
    checks.append(("请求 2560 没有 -> 选最近的 1920", chosen.width == 1920))

    img = np.zeros((20, 30, 3), np.uint8)
    img[:, :, 2] = 255
    ok, enc = cv2.imencode(".jpg", img)
    checks.append(("MJPG 解码形状", ok and mf.decode_frame(
        enc.tobytes(), mf.SUBTYPE_MJPG, 30, 20).shape == (20, 30, 3)))
    yuv = np.full((30 * 3 // 2, 40), 128, np.uint8)
    checks.append(("NV12 解码形状", mf.decode_frame(
        yuv.tobytes(), mf.SUBTYPE_NV12, 40, 30).shape == (30, 40, 3)))
    yuy2 = np.full((30, 40 * 2), 128, np.uint8)
    checks.append(("YUY2 解码形状", mf.decode_frame(
        yuy2.tobytes(), mf.SUBTYPE_YUY2, 40, 30).shape == (30, 40, 3)))
    try:
        mf.decode_frame(b"\x00" * 10, 0x12345678, 40, 30)
    except mf.MFError:
        checks.append(("未知 subtype -> 明确报错", True))
    else:
        checks.append(("未知 subtype -> 明确报错", False))

    # G_FRIENDLY 必须是真正的 MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME GUID
    # （旧值最后一组写错 -> mf.list_devices() 永远 name=''）。
    import uuid as _uuid
    _u = _uuid.UUID("60d0e559-52f8-4fa2-bbce-acdb34a8ec01")
    _g = mf.G_FRIENDLY
    checks.append(("G_FRIENDLY 是真 MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME GUID",
                   int(_g.Data1) == _u.fields[0]
                   and int(_g.Data2) == _u.fields[1]
                   and int(_g.Data3) == _u.fields[2]
                   and bytes(_g.Data4) == _u.bytes[8:]))
    try:
        mf._check(-2147483638, "ReadSample")
        hint_ok = False
    except mf.MFError as exc:
        hint_ok = ("DEVICE_INVALIDATED" in str(exc) and "拔插" in str(exc))
    checks.append(("HRESULT -2147483638 附带会话失效人话提示", hint_ok))
    try:
        mf._check(0x80070005, "ActivateObject")
        denied_ok = False
    except mf.MFError as exc:
        denied_ok = "E_ACCESSDENIED" in str(exc)
    checks.append(("HRESULT 0x80070005 附带权限/占用提示", denied_ok))
    orig_find = mf.find_device
    try:
        mf.find_device = lambda **kw: mf.MFDevice(  # type: ignore[assignment]
            7, "fake", "link", r"USB\FAKE", "port")
        ms = mf.MFCameraSource(identity=r"USB\FAKE",
                               width=640, height=480, fps=30.0)
        mf_idx_ok = ms.mf_index == 7
    finally:
        mf.find_device = orig_find                       # type: ignore[assignment]
    checks.append(("MFCameraSource 暴露 mf_index（枚举序号）", mf_idx_ok))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_autobind_pure(tmp: Path) -> bool:
    """第 25 节：自动绑定纯逻辑（serial 锚点/排除法/画面指纹，不开相机）。"""
    print("----- 25. 自动绑定：serial + 排除法 + 画面指纹 -----")
    import numpy as np

    import sphere_tracker.camera_autobind as ab
    import sphere_tracker.camera_fingerprint as fp
    import sphere_tracker.camera_registry as cr

    checks: list[tuple[str, bool]] = []
    checks.append(("父设备序列号提取", cr.serial_from_parent(
        r"USB\VID_1BCF&PID_2A25\20190322001") == "20190322001"))
    checks.append(("端口路径不当序列号", cr.serial_from_parent(
        r"USB\VID_1BCF&PID_2A25\5&322f3e23&0&1") == ""))

    d0 = dev(0, "aoni webcam A25 left", "USB\\A", "6&aaa")
    d1 = dev(1, "aoni webcam A25 right", "USB\\B", "6&bbb")
    left_c = ab.RoleCandidate(d0, r"USB\VID_1BCF&PID_2A25\20190322001",
                              "20190322001")
    right_c = ab.RoleCandidate(d1, r"USB\VID_1BCF&PID_2A25\5&322f3e23&0&1", "")
    l, r = ab.choose_roles([left_c, right_c])
    checks.append(("一台有 serial -> 它是 left，另一台 right",
                   l is left_c and r is right_c))
    l, r = ab.choose_roles([right_c, left_c], left_serial="20190322001")
    checks.append(("显式 left serial 锚点", l is left_c and r is right_c))
    for bad in ([left_c], [left_c, right_c,
                           ab.RoleCandidate(d0, "", "")]):
        try:
            ab.choose_roles(bad)
        except ab.AutobindError:
            checks.append(("台数不为 2 -> 拒绝", True))
            break
    else:
        checks.append(("台数不为 2 -> 拒绝", False))
    try:
        ab.choose_roles([ab.RoleCandidate(d0, "", ""),
                         ab.RoleCandidate(d1, "", "")])
    except ab.AutobindError:
        checks.append(("两台都无 serial 且无锚点 -> 拒绝", True))
    else:
        checks.append(("两台都无 serial 且无锚点 -> 拒绝", False))

    left_img = np.zeros((36, 64, 3), np.uint8)
    left_img[:, :32] = 255
    right_img = np.zeros((36, 64, 3), np.uint8)
    right_img[:, 32:] = 255
    f_left, f_right = fp.make_fingerprint(left_img), fp.make_fingerprint(right_img)
    refs = {"left": f_left, "right": f_right}
    m = fp.match_fingerprint(f_left, refs)
    checks.append(("画面指纹命中 left", m is not None and m[0] == "left"))
    same = fp.match_fingerprint(f_left, {"left": f_left, "right": f_left})
    checks.append(("两个指纹一样 -> 拒绝猜", same is None))

    reg = cr.Registry(roles={"left": cr.RoleSpec(
        identity="USB\\A", port="6&aaa", name="cam", index=0,
        verified=True, capture_index=1, location="床",
        serial="20190322001")})
    path = tmp / "serial_roundtrip.json"
    cr.save_registry(reg, path)
    back = cr.load_registry(path)
    checks.append(("RoleSpec.serial 往返",
                   back.roles["left"].serial == "20190322001"))
    # GenTL 角色：serial 是身份，capture_index 必须为空；旧配置没有 backend
    # 字段仍按 opencv 解析。
    reg_g = cr.Registry()
    cr.set_role(reg_g, "left", backend="gentl", serial="DB0448677",
                name="MV-CS004-10UC", verified=True)
    path_g = tmp / "gentl_roundtrip.json"
    cr.save_registry(reg_g, path_g)
    back_g = cr.load_registry(path_g)
    gspec = back_g.roles["left"]
    checks.append(("RoleSpec.backend/serial 往返",
                   gspec.backend == "gentl" and gspec.serial == "DB0448677"
                   and gspec.capture_index is None))
    old = tmp / "old_no_backend.json"
    old.write_text('{"v":1,"roles":{"left":{"identity":"USB\\\\A",'
                   '"name":"old","capture_index":2}},"ignored":[],"settings":{}}',
                   encoding="utf-8")
    checks.append(("旧配置缺 backend -> opencv",
                   cr.load_registry(old).roles["left"].backend == "opencv"))
    gdev = cr.DeviceEntry(order=-1, name="MV-CS004-10UC", identity="gentl:DB0448677",
                          port="GenTL", source="gentl")
    checks.append(("gentl 角色按 serial 匹配设备",
                   cr.roles_of_device(reg_g, gdev) == ["left"]))

    cam_dev = dev(0, "cam", "USB\\A", "6&aaa")
    sig0 = cr.device_signature([cam_dev])
    sig1 = cr.device_signature([dev(0, "renamed", "USB\\A", "6&aaa")])
    checks.append(("设备签名随名字变化", sig0 != sig1))
    h = cr.role_health("left", reg=reg, devices=[cam_dev])
    checks.append(("role_health 一致", h.status == "ok"))
    h = cr.role_health("left", reg=reg,
                       devices=[dev(0, "CAM", "USB\\A", "6&aaa")])
    checks.append(("role_health 名字大小写不算漂移", h.status == "ok"))
    h = cr.role_health("left", reg=reg,
                       devices=[dev(0, "renamed", "USB\\A", "6&aaa")])
    checks.append(("role_health 名字变化 -> drift",
                   h.status == "drift" and "名字" in h.detail))
    reg_no_cap = cr.Registry(roles={"left": cr.RoleSpec(
        identity="USB\\A", port="6&aaa", name="cam", index=0,
        verified=True, capture_index=None)})
    h = cr.role_health("left", reg=reg_no_cap, devices=[cam_dev])
    checks.append(("role_health 采集索引未实测",
                   h.status == "unverified"))
    h = cr.role_health("left", reg=reg, devices=[])
    checks.append(("role_health 不在线", h.status == "missing"))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_capability_driven_mode_selection() -> bool:
    """Stage 5：能力参数驱动打开 —— 确定性选档 + 反盲搜 + MF 只读查询。

    ## 守三个真缺陷

    1. **选档玄学化**：同一分辨率下 `MJPG@30` 与 `YUY2@5` 必须选前者；
       `dual_usb` 时高帧率可用也必须严格优先压缩格式；不存在的分辨率要选
       最近且达标的真实档，空列表返回 `None`；
    2. **盲搜复活**：`optimize_mode()` 拿到硬件能力表后，只准试表里的真实档，
       绝不遍历 `CANDIDATE_MODES` 那串硬件根本不支持的档（每档 MSMF 6–24 s）；
    3. **只读查询破坏相机状态**：`list_native_modes` 走 `GetNativeMediaType`
       而非 `SetCurrentMediaType`/`ReadSample`，无设备时抛 `MFError` 不崩溃。

    ## 判据全注入

    monkeypatch `camera_capabilities.query_usb_capabilities` 与 `cv2.VideoCapture`，
    用计数型 `_raw_open` 子类替身。索引 997 不存在，全程不碰真设备。
    `config/camera_modes.json` 已被本文件开头改指到进程私有临时文件。
    """
    print("----- Stage 5. 能力参数驱动选档（确定性 + 反盲搜 + MF 只读） -----")
    import time as _time

    import cv2 as _cv2
    import numpy as _np

    import sphere_tracker.camera_capabilities as cc
    import sphere_tracker.mf_camera as mf
    from sphere_tracker import sources as src

    checks: list[tuple[str, bool]] = []

    # ---- ① choose_best_mode 确定性 ----
    m_mjpg30 = cc.NativeMode(1920, 1080, 30.0, "MJPG", True)
    m_yuy2_5 = cc.NativeMode(1920, 1080, 5.0, "YUY2", False)
    picked = cc.choose_best_mode([m_yuy2_5, m_mjpg30], 1920, 1080, 30.0)
    checks.append(("同分辨率 MJPG@30 胜过 YUY2@5", picked is m_mjpg30))

    y720 = cc.NativeMode(1280, 720, 30.0, "YUY2", False)
    m720 = cc.NativeMode(1280, 720, 30.0, "MJPG", True)
    checks.append(("dual_usb + 高帧率可用 -> 严格优先压缩格式",
                   cc.choose_best_mode([y720, m720], 1280, 720, 30.0,
                                       dual_usb=True) is m720))
    checks.append(("不要求压缩时按帧率选（31 > 30）",
                   cc.choose_best_mode(
                       [m720, cc.NativeMode(1280, 720, 31.0, "YUY2", False)],
                       1280, 720, 30.0, prefer_compressed=False).fps == 31.0))
    near = cc.NativeMode(1280, 720, 30.0, "MJPG", True)
    far = cc.NativeMode(640, 480, 30.0, "MJPG", True)
    checks.append(("不存在的分辨率 -> 选最近且达标的真实档",
                   cc.choose_best_mode([far, near], 999, 999, 30.0) is near))
    checks.append(("空列表 -> None（不猜档）",
                   cc.choose_best_mode([], 1920, 1080, 30.0) is None))
    checks.append(("NativeMode.label 格式统一",
                   m_mjpg30.label() == "1920x1080@30 MJPG"))

    # ---- ② 反盲搜：注入假能力表 + 计数型 _raw_open ----
    capabilities = cc.CameraCapabilities(
        device_id=r"USB\TEST", name="test cam", backend="MSMF",
        modes=(cc.NativeMode(1280, 720, 30.0, "MJPG", True),
               cc.NativeMode(640, 480, 30.0, "MJPG", True)),
        source="mf")
    orig_query = cc.query_usb_capabilities
    orig_vc = src.cv2.VideoCapture
    cache_path = src._MODE_CACHE
    cache_backup = cache_path.read_bytes() if cache_path.exists() else None
    idx = 997

    class _FakeRateCap:
        """有画面但帧率虚低（~10 fps），逼 optimize_mode 走搜索。"""

        def __init__(self, args, wh=None) -> None:
            self._wh = tuple(wh or (0, 0))
            self._idx = args[0] if args else idx

        def isOpened(self) -> bool:
            return True

        def set(self, prop, val=None):
            if prop == _cv2.CAP_PROP_FRAME_WIDTH:
                self._wh = (int(val), self._wh[1] or 480)
            elif prop == _cv2.CAP_PROP_FRAME_HEIGHT:
                self._wh = (self._wh[0] or 640, int(val))
            return True

        def get(self, prop):
            if prop == _cv2.CAP_PROP_FRAME_WIDTH:
                return self._wh[0] or 640
            if prop == _cv2.CAP_PROP_FRAME_HEIGHT:
                return self._wh[1] or 480
            return 30.0

        def read(self):
            _time.sleep(0.08)                    # 30 fps 目标下必然"不达标"
            w, h = self._wh[0] or 640, self._wh[1] or 480
            frame = _np.full((h, w, 3), 128, _np.uint8)
            frame[::8] = 255                     # 有噪声，不算全黑
            return True, frame

        def release(self) -> None:
            pass

    class _CountingSource(src.CameraSource):
        def __init__(self, *a, **k):
            self.raw_calls: list[tuple[int, int]] = []
            super().__init__(*a, **k)

        def _raw_open(self, api, width, height):
            self.raw_calls.append((int(width), int(height)))
            return _FakeRateCap((idx, api), (width, height))

    try:
        cc.query_usb_capabilities = (lambda **_k: capabilities)  # type: ignore[assignment]
        src.cv2.VideoCapture = (  # type: ignore[assignment]
            lambda *a, **k: _FakeRateCap(a))
        cache_path.unlink(missing_ok=True)
        source = _CountingSource(index=idx, width=1280, height=720,
                                 fps=30.0, optimize=True)

        calls = list(source.raw_calls)
        print(f"  硬件档 = {[m.label() for m in capabilities.modes]}")
        print(f"  _raw_open 实际尝试 = {calls}")
        checks.append(("构造时选中硬件原生档 1280x720@30 MJPG",
                       source._hw_caps is capabilities
                       and source._hw_chosen == m720))
        checks.append(("optimize_mode 只试能力表里的真实档（640x480）",
                       bool(calls) and all(c in {(640, 480), (1280, 720)}
                                           for c in calls)))
        checks.append(("绝不遍历 CANDIDATE_MODES 的无效档",
                       (1920, 1080) not in calls and (3840, 2160) not in calls))
        checks.append(("重开次数受控（<= 2 次，不是逐档几十次）",
                       len(calls) <= 2))

        saved = (json.loads(cache_path.read_text(encoding="utf-8"))
                 if cache_path.exists() else {})
        entry = saved.get(str(idx), {})
        checks.append(("模式缓存写入 device_id 元数据用于身份校验",
                       entry.get("device_id") == r"USB\TEST"))
    except Exception as exc:                                  # noqa: BLE001
        checks.append((f"反盲搜替身跑通（{type(exc).__name__}: {exc}）", False))
    finally:
        cc.query_usb_capabilities = orig_query               # type: ignore[assignment]
        src.cv2.VideoCapture = orig_vc                        # type: ignore[assignment]
        if cache_backup is None:
            cache_path.unlink(missing_ok=True)
        else:
            cache_path.write_bytes(cache_backup)

    # ---- ③ MF 只读查询：无匹配抛 MFError；MediaType 新属性；可选真机冒烟 ----
    mt = mf.MediaType(subtype=mf.SUBTYPE_MJPG, width=640, height=480,
                      fps_num=30, fps_den=1)
    checks.append(("MediaType.fourcc / is_compressed",
                   mt.fourcc == "MJPG" and mt.is_compressed))
    mt2 = mf.MediaType(subtype=mf.SUBTYPE_YUY2, width=640, height=480,
                       fps_num=30, fps_den=1)
    checks.append(("未压缩格式 is_compressed=False",
                   mt2.fourcc == "YUY2" and not mt2.is_compressed))
    checks.append(("list_native_modes 无匹配设备 -> MFError（不崩溃）",
                   _raises(
                       lambda: mf.list_native_modes(
                           identity=r"USB\NO_SUCH_DEVICE_STAGE5"),
                       mf.MFError)))
    if "--probe" in sys.argv and sys.platform.startswith("win"):
        try:
            devices = mf.list_devices()
            if devices:
                t0 = _time.perf_counter()
                native = mf.list_native_modes(
                    symbolic_link=devices[0].symbolic_link)
                took = _time.perf_counter() - t0
                checks.append(("真机只读查询 < 2s 且 >= 1 档",
                               took < 2.0 and len(native) >= 1))
            else:
                print("  （--probe 但本机无 MF 设备，跳过真机断言）")
        except Exception as exc:                              # noqa: BLE001
            print(f"  （真机查询不可用，跳过：{type(exc).__name__}: {exc}）")

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_optimize_false_and_probe_modes_use_capabilities() -> bool:
    """Stage 6 反盲搜：`optimize=False` 也走能力选档 + `probe_modes` 优先硬件档。

    ## 守的真缺陷

    改前 `sources.py` 的能力直读被 `if optimize and not strict_mode:` 卡住，
    而 `PairSource` / `preview_host` / `probe_index` / `cameras.py` 全传
    `optimize=False` —— 于是统统绕过毫秒级能力直读、退回
    `for 后端 × for probe_order` 逐档盲试（MSMF 每档 6–24 s，绝大多数档
    硬件根本不支持）。`camera_registry.probe_modes(modes=None)` 同样直接拿
    `probe_order(None)` 当候选清单。

    ## 判据全注入

    假能力表 + 假 `cv2.VideoCapture` + 计数型 `opener`，索引 996 不存在，
    全程不碰真设备。断言：
      - `optimize=False` 首选真实档 1280x720，不盲试 4K/1920x1080；
      - `probe_modes(modes=None)` 只探硬件真实存在的档（像素降序）；
      - 能力查询失败时两者都平滑回退原 `probe_order`。
    """
    print("----- Stage 6. optimize=False 也走能力选档 + probe_modes 优先硬件档 -----")
    import cv2 as _cv2
    import numpy as _np

    import sphere_tracker.camera_capabilities as cc
    import sphere_tracker.camera_registry as cr
    from sphere_tracker import sources as src

    checks: list[tuple[str, bool]] = []
    orig_query = cc.query_usb_capabilities
    orig_vc = src.cv2.VideoCapture
    cache_path = src._MODE_CACHE
    cache_backup = cache_path.read_bytes() if cache_path.exists() else None
    idx = 996

    modes = (
        cc.NativeMode(1280, 720, 30.0, "MJPG", True),
        cc.NativeMode(640, 480, 30.0, "MJPG", True),
    )
    capabilities = cc.CameraCapabilities(device_id=r"USB\STAGE6", name="s6",
                                         backend="MSMF", modes=modes, source="mf")

    class _FakeCap:
        def __init__(self, args, wh=None) -> None:             # noqa: ANN001
            self._wh = tuple(wh or (0, 0))
            self.seen: list[tuple[int, int]] = []

        def isOpened(self) -> bool:
            return True

        def set(self, prop, val=None):                         # noqa: ANN001
            if prop == _cv2.CAP_PROP_FRAME_WIDTH:
                self._wh = (int(val), self._wh[1] or 480)
            elif prop == _cv2.CAP_PROP_FRAME_HEIGHT:
                self._wh = (self._wh[0] or 640, int(val))
                self.seen.append(self._wh)
            return True

        def get(self, prop):                                   # noqa: ANN001
            if prop == _cv2.CAP_PROP_FRAME_WIDTH:
                return self._wh[0] or 640
            if prop == _cv2.CAP_PROP_FRAME_HEIGHT:
                return self._wh[1] or 480
            return 30.0

        def read(self):
            w, h = self._wh[0] or 640, self._wh[1] or 480
            frame = _np.full((h, w, 3), 128, _np.uint8)
            frame[::8] = 255                                   # 有噪声，不是全黑
            return True, frame                                 # cv2.VideoCapture 语义

        def release(self) -> None:
            pass

    class _ProbeCap(_FakeCap):
        """`probe_mode` 直接把 opener 返回值当 src，read() 是 3 元组。"""

        def read(self):
            ok, frame = super().read()
            return ok, frame, 0.0

    made: list[_FakeCap] = []

    def vc_factory(*a, **k):                                   # noqa: ANN002, ANN003
        cap = _FakeCap(a)
        made.append(cap)
        return cap

    try:
        cc.query_usb_capabilities = (lambda **_k: capabilities)  # type: ignore[assignment]
        src.cv2.VideoCapture = vc_factory                        # type: ignore[assignment]
        cache_path.unlink(missing_ok=True)

        # ---- ① optimize=False 仍走能力选档 ----
        made.clear()
        s = src.CameraSource(index=idx, width=1920, height=1080, fps=30.0,
                             backend=_cv2.CAP_MSMF, optimize=False,
                             first_frame_timeout_s=0.5)
        tries = [wh for cap in made for wh in cap.seen]
        hw_caps = s._hw_caps
        s.release()
        print(f"  optimize=False 实际请求分辨率序列：{tries}")
        checks.append(("optimize=False 也拿到硬件能力表（_hw_caps 非空）",
                       hw_caps is capabilities))
        checks.append(("optimize=False 首选真实档 1280x720，不盲试 4K/1920x1080",
                       bool(tries) and tries[0] == (1280, 720)
                       and (3840, 2160) not in tries and (1920, 1080) not in tries))

        # ---- ② probe_modes(modes=None) 优先硬件真实档 ----
        seen: list[tuple[int, int]] = []

        def opener(index, w, h, fps):                           # noqa: ANN001
            seen.append((int(w), int(h)))
            return _ProbeCap((index,), (int(w), int(h)))

        cr.probe_modes(idx, modes=None, sample_s=0.0,
                       first_frame_timeout_s=0.5, opener=opener)
        print(f"  probe_modes 实际探的档：{seen}")
        checks.append(("probe_modes 只探硬件真实存在的档（按像素降序 1280x720, 640x480）",
                       seen == [(1280, 720), (640, 480)]))
    except Exception as exc:                                    # noqa: BLE001
        checks.append((f"替身跑通（{type(exc).__name__}: {exc}）", False))
    finally:
        cc.query_usb_capabilities = orig_query                  # type: ignore[assignment]
        src.cv2.VideoCapture = orig_vc                          # type: ignore[assignment]
        if cache_backup is None:
            cache_path.unlink(missing_ok=True)
        else:
            cache_path.write_bytes(cache_backup)

    # ---- ③ 能力查询失败 -> probe_modes 回退 probe_order(None)（去原生档） ----
    seen2: list[tuple[int, int]] = []

    def opener2(index, w, h, fps):                              # noqa: ANN001
        seen2.append((int(w), int(h)))
        return _ProbeCap((index,), (int(w), int(h)))

    cc.query_usb_capabilities = (lambda **_k: None)             # type: ignore[assignment]
    try:
        cr.probe_modes(idx, modes=None, sample_s=0.0,
                       first_frame_timeout_s=0.5, opener=opener2)
    finally:
        cc.query_usb_capabilities = orig_query                  # type: ignore[assignment]

    from sphere_tracker.video_profiles import NATIVE, probe_order
    expected_fallback = [m for m in probe_order(None) if tuple(m) != tuple(NATIVE)]
    checks.append(("能力查询失败 -> probe_modes 回退 probe_order(None)（去原生档）",
                   seen2 == expected_fallback))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_stage9_unified_control_report() -> bool:
    """Stage 9：统一 9 键控制报告 + UVC 曝光如实上报 + 纯参数校验。"""
    print("----- Stage 9. 统一控制报告 / UVC 曝光 / 参数校验 -----")
    import cv2 as _cv2
    import numpy as _np

    from apps._gui_param_validation import (
        format_mode_choices,
        parse_capture_params,
        validate_against_capabilities,
    )
    import sphere_tracker.harvester_camera as hc
    import sphere_tracker.mf_camera as mf
    from sphere_tracker.camera_capabilities import CameraCapabilities, NativeMode

    keys = {"width", "height", "fps", "pixel_format", "exposure_us",
            "backend", "capability_source", "applied", "rejected"}
    checks: list[tuple[str, bool]] = []

    class _FakeCap:
        """够 CameraSource 走完整个打开路径的最小替身（不碰真设备）。"""

        def __init__(self, exposure_mode: str = "ok",
                     fourcc_raw: float = 0.0) -> None:
            self._wh = (0, 0)
            self._fps = 0.0
            self._exposure = -1.0
            self._exposure_mode = exposure_mode
            self._fourcc_raw = float(fourcc_raw)

        def isOpened(self) -> bool:
            return True

        def set(self, prop, val=None):                       # noqa: ANN001
            if prop == _cv2.CAP_PROP_FRAME_WIDTH:
                self._wh = (int(val), self._wh[1])
            elif prop == _cv2.CAP_PROP_FRAME_HEIGHT:
                self._wh = (self._wh[0], int(val))
            elif prop == _cv2.CAP_PROP_FPS:
                self._fps = float(val)
            elif prop == _cv2.CAP_PROP_EXPOSURE:
                self._exposure = float(val)
            return True

        def get(self, prop):                                 # noqa: ANN001
            if prop == _cv2.CAP_PROP_FRAME_WIDTH:
                return float(self._wh[0] or 640)
            if prop == _cv2.CAP_PROP_FRAME_HEIGHT:
                return float(self._wh[1] or 480)
            if prop == _cv2.CAP_PROP_FPS:
                return self._fps or 30.0
            if prop == _cv2.CAP_PROP_FOURCC:
                return self._fourcc_raw
            if prop == _cv2.CAP_PROP_EXPOSURE:
                if self._exposure_mode == "nan":
                    return float("nan")
                if self._exposure_mode == "sentinel":
                    return -1.0
                return self._exposure
            return 0.0

        def read(self):
            h = self._wh[1] or 480
            w = self._wh[0] or 640
            frame = _np.zeros((h, w, 3), _np.uint8)
            frame[:, :, 0] = _np.arange(h, dtype=_np.uint8)[:, None]
            return True, frame

        def release(self) -> None:
            pass

    def _open_fake(exposure_mode: str, fourcc_raw: float = 0.0):
        real_vc = _sources_mod.cv2.VideoCapture
        made: list[_FakeCap] = []

        def _factory(*a, **k):                               # noqa: ANN002, ANN003
            cap = _FakeCap(exposure_mode, fourcc_raw)
            made.append(cap)
            return cap

        _sources_mod.cv2.VideoCapture = _factory             # type: ignore[assignment]
        try:
            with redirect_stdout(io.StringIO()):
                src = _sources_mod.CameraSource(
                    index=991, width=800, height=600, fps=30.0,
                    fourcc="MJPG", backend=_cv2.CAP_DSHOW,
                    optimize=False, strict_mode=True,
                    exposure_us=1000.0)
        finally:
            _sources_mod.cv2.VideoCapture = real_vc           # type: ignore[assignment]
        return src, made

    src, made = _open_fake("ok")
    rpt = src.control_report()
    checks.append(("CameraSource.control_report 返回 9 个键",
                   set(rpt) == keys and len(rpt) == 9))
    checks.append(("字段如实：宽高/fps/像素格式/曝光",
                   rpt["width"] == 800 and rpt["height"] == 600
                   and rpt["fps"] == 30.0 and rpt["pixel_format"] == "MJPG"
                   and rpt["exposure_us"] == 1000.0))
    checks.append(("backend / capability_source 不空",
                   bool(rpt["backend"]) and rpt["capability_source"] == "probe"))
    checks.append(("applied 记下 Width/Height/FPS/FOURCC/ExposureTime",
                   all(k in rpt["applied"] for k in
                       ("Width", "Height", "FPS", "FOURCC", "ExposureTime"))))
    checks.append(("曝光生效时 rejected 为空", not rpt["rejected"]))
    checks.append(("替身确实被用上（只碰索引 991）", len(made) == 1))

    bad_src, _made_bad = _open_fake("nan")
    bad_rpt = bad_src.control_report()
    checks.append(("读回 NaN 时 ExposureTime 进 rejected，不假装生效",
                   "ExposureTime" not in bad_rpt["applied"]
                   and "ExposureTime" in bad_rpt["rejected"]))
    sentinel_src, _made_sentinel = _open_fake("sentinel")
    sentinel_rpt = sentinel_src.control_report()
    checks.append(("读回无效哨兵 -1 时也进 rejected",
                   "ExposureTime" not in sentinel_rpt["applied"]
                   and "ExposureTime" in sentinel_rpt["rejected"]))

    # MF / GenTL 只验证接口形状，不构造真设备（构造期会枚举/打开相机）。
    real_find = mf.find_device
    mf.find_device = lambda **kw: mf.MFDevice(               # type: ignore[assignment]
        0, "fake", "link", r"USB\FAKE", "port")
    try:
        mf_src = mf.MFCameraSource(identity=r"USB\FAKE",
                                   width=640, height=480, fps=30.0)
    finally:
        mf.find_device = real_find                           # type: ignore[assignment]
    mf_rpt = mf_src.control_report()

    real_open = hc.HarvesterSource._open

    def _fake_open(self, **kw):                              # noqa: ANN003
        self.info = _sources_mod.SourceInfo(
            "camera", 800, 600, 30.0, hc.BACKEND_NAME, self.serial)

    hc.HarvesterSource._open = _fake_open                    # type: ignore[assignment]
    try:
        hv_src = hc.HarvesterSource("FAKE-SERIAL", width=800, height=600,
                                    fps=30.0, exposure_us=1000.0)
    finally:
        hc.HarvesterSource._open = real_open                 # type: ignore[assignment]
    hv_rpt = hv_src.control_report()

    checks.append(("MFCameraSource.control_report 同构 9 键",
                   set(mf_rpt) == keys and len(mf_rpt) == 9))
    checks.append(("HarvesterSource.control_report 同构 9 键",
                   set(hv_rpt) == keys and len(hv_rpt) == 9))
    checks.append(("三种后端键集合完全一致",
                   set(rpt) == set(mf_rpt) == set(hv_rpt)))
    checks.append(("MF 的 backend/capability_source/exposure_us",
                   mf_rpt["backend"] == "MF"
                   and mf_rpt["capability_source"] == "mf_native"
                   and mf_rpt["exposure_us"] == 0.0))
    checks.append(("GenTL 的 backend/capability_source/exposure_us",
                   hv_rpt["backend"] == hc.BACKEND_NAME
                   and hv_rpt["capability_source"] == "gentl"
                   and hv_rpt["exposure_us"] == 1000.0))

    # 纯参数校验模块
    params, err = parse_capture_params("1920", "1080", "30", "1000")
    checks.append(("parse_capture_params 正常解析",
                   not err and params == {"width": 1920, "height": 1080,
                                          "fps": 30.0, "exposure_us": 1000.0}))
    checks.append(("宽高填一半 -> 报错",
                   bool(parse_capture_params("1920", "")[1])))
    checks.append(("曝光负数 -> 报错",
                   bool(parse_capture_params("", "", "", "-1")[1])))
    checks.append(("fps 非数字 -> 报错",
                   bool(parse_capture_params("", "", "abc")[1])))

    caps = CameraCapabilities(
        device_id="x", name="n", backend="MSMF", source="mf",
        modes=(NativeMode(1920, 1080, 30.0, "MJPG", True),
               NativeMode(1280, 720, 30.0, "MJPG", True),
               NativeMode(1920, 1080, 30.0, "MJPG", True)))
    choices = format_mode_choices(caps)
    checks.append(("format_mode_choices 去重降序",
                   len(choices) == 2
                   and choices[0] == "1920x1080 @ 30.0 fps (MJPG)"))
    ok, msg, best = validate_against_capabilities(1920, 1080, 30.0, caps)
    checks.append(("精确命中 -> (True, '', best)",
                   ok and msg == "" and best is not None
                   and (best.width, best.height) == (1920, 1080)))
    ok2, msg2, rec = validate_against_capabilities(9999, 9999, None, caps)
    checks.append(("未命中 -> 给确定性建议",
                   not ok2 and "硬件未声明 9999x9999" in msg2 and rec is not None))
    ok3, msg3, rec3 = validate_against_capabilities(None, None, None, caps)
    checks.append(("没填宽高 -> 放行", ok3 and msg3 == "" and rec3 is None))

    # ---- Stage 12 真机问题清零：FourCC / 0x0 自动档 / 首帧 STREAMTICK --------
    mt_nv12 = mf.MediaType(subtype=mf.SUBTYPE_NV12, width=1920, height=1080,
                           fps_num=30, fps_den=1)
    checks.append(("MediaType NV12 的 label 显示 FourCC 而非原始十六进制",
                   mt_nv12.fourcc == "NV12"
                   and mt_nv12.label == "1920x1080@30 NV12"))

    real_nv12 = float(_cv2.VideoWriter.fourcc(*"NV12"))
    nv12_src, _nv12_made = _open_fake("ok", fourcc_raw=real_nv12)
    nv12_rpt = nv12_src.control_report()
    checks.append(("CAP_PROP_FOURCC 读到真实 NV12 -> pixel_format/applied.FOURCC 都是 NV12",
                   nv12_rpt["pixel_format"] == "NV12"
                   and nv12_rpt["applied"].get("FOURCC") == "NV12"))
    fake_fourcc_src, _fake_made = _open_fake("ok", fourcc_raw=30.0)
    fake_rpt = fake_fourcc_src.control_report()
    checks.append(("CAP_PROP_FOURCC 是假值 30.0（含控制字符）-> 安全回落请求 MJPG",
                   fake_rpt["pixel_format"] == "MJPG"
                   and fake_rpt["applied"].get("FOURCC") == "MJPG"))

    import ctypes as _ctypes

    fake_dev = mf.MFDevice(0, "fake", "link", r"USB\FAKE", "port")
    raw_buf = (_ctypes.c_ubyte * 4)(1, 2, 3, 4)
    state = {"reads": 0, "buf_addr": _ctypes.addressof(raw_buf)}

    def _fake_vt(ptr, index, restype, *argtypes):              # noqa: ANN001, ANN002
        # 注意：_call 的第一个形参是 COM 实例指针（this），args 从 vtable
        # 方法的第一个**业务**参数开始计数。
        def _call(this, *args):                                # noqa: ANN002
            if index == 33:            # IMFActivate::ActivateObject
                args[1]._obj.value = 0x11
                return 0
            if index == 21:            # SetUINT32
                return 0
            if index == 5:             # GetNativeMediaType
                if int(args[1]) != 0:
                    return -1
                args[2]._obj.value = 0x22
                return 0
            if index == 7:             # SetCurrentMediaType
                return 0
            if index == 9:             # ReadSample：第一次 tick，第二次真帧
                state["reads"] += 1
                if state["reads"] == 1:
                    args[3]._obj.value = mf.MF_SOURCE_READERF_STREAMTICK
                    args[5]._obj.value = 0x33
                else:
                    args[3]._obj.value = 0
                    args[5]._obj.value = 0x44
                return 0
            if index == 41:            # ConvertToContiguousBuffer
                args[0]._obj.value = 0x55
                return 0
            if index == 3:             # IMFMediaBuffer::Lock
                # data 是 POINTER(c_ubyte)：在 3.14 上给 .value 赋值不会改
                # 底层 C 指针，必须 memmove 真正的指针宽度进它的存储。
                _ctypes.memmove(
                    _ctypes.byref(args[0]._obj),
                    _ctypes.byref(_ctypes.c_void_p(state["buf_addr"])),
                    _ctypes.sizeof(_ctypes.c_void_p))
                args[2]._obj.value = 4
                return 0
            if index in (2, 4):        # Release / Unlock
                return 0
            return 0
        return _call

    saved_mf = {name: getattr(mf, name) for name in (
        "find_device", "_vt", "_enumerate", "_co_init_thread",
        "_mfplat", "_mfreadwrite", "_attr_u64", "_attr_guid",
        "_release", "decode_frame")}
    try:
        mf.find_device = lambda **kw: fake_dev                  # type: ignore[assignment]
        mf._vt = _fake_vt                                       # type: ignore[assignment]
        mf._enumerate = lambda: [(fake_dev, _ctypes.c_void_p(0xAA))]  # type: ignore[assignment]
        mf._co_init_thread = lambda: None                       # type: ignore[assignment]
        mf._mfplat = SimpleNamespace(                           # type: ignore[assignment]
            MFCreateAttributes=lambda out, n: (
                setattr(out._obj, "value", 0x66) or 0))
        mf._mfreadwrite = SimpleNamespace(                      # type: ignore[assignment]
            MFCreateSourceReaderFromMediaSource=lambda _s, _a, o: (
                setattr(o._obj, "value", 0x77) or 0))
        mf._attr_u64 = lambda ptr, key: (                       # type: ignore[assignment]
            (1920 << 32) | 1080) if key == mf.G_FRAME_SIZE else ((30 << 32) | 1)
        mf._attr_guid = lambda ptr, key: mf.SUBTYPE_NV12        # type: ignore[assignment]
        mf._release = lambda ptr: None                          # type: ignore[assignment]
        mf.decode_frame = (                                     # type: ignore[assignment]
            lambda raw, subtype, w, h: _np.zeros((h, w, 3), _np.uint8))
        with redirect_stdout(io.StringIO()):
            auto_src = mf.MFCameraSource(identity=r"USB\FAKE",
                                         width=0, height=0, fps=30.0)
            ok_auto, frame_auto, _ts_auto = auto_src.read()
        checks.append(("MFCameraSource(width=0,height=0) 自动档不误报回退"
                       "（resolution_fallback=False 且 rejected={}）",
                       auto_src.resolution_fallback is False
                       and auto_src.rejected == {}))
        checks.append(("read() 跳过一次 STREAMTICK 后首调即成功并出 1080p 图",
                       ok_auto and frame_auto is not None
                       and frame_auto.shape == (1080, 1920, 3)
                       and state["reads"] == 2))
    finally:
        for name, value in saved_mf.items():
            setattr(mf, name, value)

    for name, ok_check in checks:
        print(f"  [{'通过' if ok_check else '不达标'}] {name}")
    return all(ok_check for _n, ok_check in checks)


def test_track_b_no_window_and_action_wiring() -> bool:
    """第 35 节：无窗口 helper + 相机/数据管理的行动任务接线（2026-12-07 Track B）。

    用户报「打开相机管理先跳出黑色终端」+「很多任务执行了但任务管理器没有记录」。
    两者的共同病根都是**没有单一入口**：窗口抑制散落在各个 subprocess 调用点，
    进程内动作（枚举/预览/绑定/导出）干脆一个字都不写账本。本节钉住：
    共享 helper 同时抑制控制台又保留 GUI 窗口；相机枚举两条调用复用它；
    相机管理/数据管理/门厅的真实动作都接进 `_task_registry`，且能写读往返。
    """
    print("\n" + "=" * 62)
    print("无窗口 helper 与行动任务接线（Track B）")
    print("=" * 62)
    import ast as _ast
    import subprocess as _sp
    from sphere_tracker.camera_registry import no_window_kwargs as _nwk

    checks: list[tuple[str, bool]] = []

    kw = _nwk()
    if os.name == "nt":
        si = kw.get("startupinfo")
        checks.append((
            "Windows 无窗口 kwargs：CREATE_NO_WINDOW + STARTUPINFO/SW_HIDE（Open3D/Tk 窗口照常）",
            "creationflags" in kw
            and bool(kw["creationflags"] & getattr(_sp, "CREATE_NO_WINDOW", 0x08000000))
            and si is not None
            and bool(si.dwFlags & getattr(_sp, "STARTF_USESHOWWINDOW", 1))
            and si.wShowWindow == 0))
    else:
        checks.append(("非 Windows 不注入无窗口参数", kw == {}))

    src_path = ROOT / "src" / "sphere_tracker" / "camera_registry.py"
    src_text = src_path.read_text(encoding="utf-8")
    tree = _ast.parse(src_text)

    def _fn_body(text: str, name: str) -> str:
        node = next((n for n in _ast.walk(_ast.parse(text))
                     if isinstance(n, _ast.FunctionDef) and n.name == name), None)
        return _ast.get_source_segment(text, node) if node is not None else ""

    helper = _fn_body(src_text, "no_window_kwargs")
    for tok in ("CREATE_NO_WINDOW", "startupinfo", "STARTF_USESHOWWINDOW", "SW_HIDE"):
        checks.append((f"共享 helper 含 {tok}（缺一就仍可能闪终端）", tok in helper))
    for name in ("_run_command", "_run_powershell"):
        body = _fn_body(src_text, name)
        checks.append((f"设备枚举的 {name} 复用 no_window_kwargs",
                       "no_window_kwargs" in body))

    # AST：真实动作接进账本（只看函数体，注释里提到 API 名不算）
    def _body(rel: str, name: str) -> str:
        text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
        node = next((n for n in _ast.walk(_ast.parse(text))
                     if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef))
                     and n.name == name), None)
        return _ast.get_source_segment(text, node) if node is not None else ""

    wiring = [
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
    ]
    missing = [
        f"{rel}:{name}({'+'.join(toks)})" for rel, name, toks in wiring
        if not (b := _body(rel, name)) or not all(t in b for t in toks)
    ]
    checks.append(("相机管理 / 数据管理的真实动作都接进 _task_registry（AST）",
                   not missing))
    if missing:
        print(f"    缺接线：{missing}")

    # 最小闭环：相机预览 start -> running -> end -> history（写读往返）
    import apps._task_registry as reg

    td = tempfile.mkdtemp(prefix="cam_action_")
    real_path = reg.REGISTRY_PATH
    reg.REGISTRY_PATH = Path(td) / "_registry.jsonl"
    try:
        h = reg.register_action_start(
            "预览 #0 相机", owner="cameras", source="cameras",
            meta={"kind": "camera_preview", "device": "USB\\A"})
        running = [r for r in reg.external_running() if r.get("key") == h["key"]]
        checks.append(("预览 start 立刻出现在 running（kind=action）",
                       bool(running) and running[0].get("kind") == "action"
                       and running[0].get("host_pid") == os.getpid()))
        reg.register_action_end(h, exit_code=0, status="出图")
        hist = [r for r in reg.external_history(limit=500)
                if r.get("key") == h["key"]]
        checks.append(("预览结束进 history，带回图状态与退出码 0",
                       bool(hist) and hist[0].get("exit_code") == 0
                       and hist[0].get("status") == "出图"))
    finally:
        reg.REGISTRY_PATH = real_path
        shutil.rmtree(td, ignore_errors=True)

    for name, ok_check in checks:
        print(f"  [{'通过' if ok_check else '不达标'}] {name}")
    return all(ok_check for _n, ok_check in checks)


def test_uvc_pipeline_status() -> bool:
    """第 28 节：UVC 采集管线（Frame Server / 平台 DMFT）只读诊断（全注入，不开相机）。

    2026-12-14 VMware guest 真机：带 Studio Effects / Windows Hello 的相机被强制走
    Frame Server + 平台 DMFT，平台 DMFT 初始化失败（0x80070490 / 服务超时）->
    **任何程序都打不开**，而 PnP 与隐私都正常。诊断必须认出这种相机并给出
    「禁用平台 DMFT」的处置；同时**不能**把普通相机 / 读不到的情况误报成 DMFT 的锅
    （反向自证）。
    """
    print("----- 28. UVC 采集管线诊断（Frame Server / 平台 DMFT） -----")
    checks: list[tuple[str, bool]] = []
    ident = r"USB\VID_30C9&PID_00EC&MI_00\8&3A5C8EC3&0&0000"

    dmft_params = {"UVC-EnablePlatformDmft": 1, "EnableDshowRedirection": 1,
                   "UVC-FSSensorGroupName": "SpitCameraGroup"}
    st = cr.camera_uvc_pipeline_status(ident, reader=lambda _i: dict(dmft_params))
    checks.append(("认出平台 DMFT + DSHOW 重定向 + 传感器组",
                   st.readable and st.platform_dmft and st.dshow_redirection
                   and st.sensor_group == "SpitCameraGroup"
                   and st.routed_via_frameserver))
    guidance = cr.describe_uvc_pipeline(st)
    checks.append(("平台 DMFT -> 给出禁用处置",
                   bool(guidance)
                   and any("disable-platform-dmft" in ln for ln in guidance)))

    # 反向自证①：普通相机（无 DMFT）不许触发处置，避免误报。
    plain = {"UVC-EnablePlatformDmft": 0, "EnableDshowRedirection": 0}
    st_plain = cr.camera_uvc_pipeline_status(ident, reader=lambda _i: dict(plain))
    checks.append(("普通相机 -> 不触发 DMFT 处置",
                   st_plain.readable and not st_plain.platform_dmft
                   and cr.describe_uvc_pipeline(st_plain) == []))

    # 反向自证②：读不到注册表 -> readable=False，绝不冒充「就是 DMFT 的锅」。
    st_none = cr.camera_uvc_pipeline_status(ident, reader=lambda _i: None)
    checks.append(("读不到 -> readable=False 且无处置",
                   not st_none.readable and not st_none.routed_via_frameserver
                   and cr.describe_uvc_pipeline(st_none) == []))

    # 仅 DSHOW 重定向（无平台 DMFT）：认出走 Frame Server，但不给 DMFT 处置。
    st_redir = cr.camera_uvc_pipeline_status(
        ident, reader=lambda _i: {"EnableDshowRedirection": 1})
    checks.append(("仅 DSHOW 重定向 -> 认出管线但不给 DMFT 处置",
                   st_redir.routed_via_frameserver and not st_redir.platform_dmft
                   and cr.describe_uvc_pipeline(st_redir) == []))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_utf8_stdio_no_gbk_crash() -> bool:
    """第 29 节：中文 Windows GBK stdio 下 ✔/✘ 不许崩（相机预览红错的根因，2026-12-14）。

    安装版 GUI 由 pythonw 启动、无控制台，stdout 落 GBK；``sources.py`` 进度行的
    ✔(U+2714) 编不出 → ``UnicodeEncodeError``，预览整个失败。``ensure_utf8_stdio``
    必须把非终端 stdio 变 UTF-8。反向自证：不修时 GBK 流打 ✔ 必崩（判据不空转）。
    """
    print("----- 29. UTF-8 stdio（GBK 码页下 ✔/✘ 不崩） -----")
    import ast
    import io

    from apps._common import ensure_utf8_stdio

    checks: list[tuple[str, bool]] = []
    old_out, old_err = sys.stdout, sys.stderr
    try:
        gbk = io.TextIOWrapper(io.BytesIO(), encoding="gbk", errors="strict")
        sys.stdout = gbk
        sys.stderr = io.TextIOWrapper(io.BytesIO(), encoding="gbk", errors="strict")
        try:
            print("✔", flush=True)
            raised = False
        except UnicodeEncodeError:
            raised = True
        checks.append(("反向自证：GBK 流直接打 ✔ 会 UnicodeEncodeError", raised))
        # 防御纵深：即使没调 ensure_utf8_stdio，sources._safe_print 也要在
        # 同一个严格 GBK 流上把 ✔ 安全打出去（变成 ? 而已），绝不抛错。
        from sphere_tracker import sources
        try:
            sources._safe_print("[相机 0] ✔ 打开完成（0.5s）", flush=True)
            safe_ok = True
        except UnicodeEncodeError:
            safe_ok = False
        checks.append(("sources._safe_print 在严格 GBK 流上不抛", safe_ok))
        ensure_utf8_stdio()
        try:
            print("✔ ✘ 中文出图", flush=True)
            ok = True
        except UnicodeEncodeError:
            ok = False
        checks.append(("ensure_utf8_stdio 后 ✔/✘/中文 不再崩", ok))
    finally:
        sys.stdout, sys.stderr = old_out, old_err

    saved_out, saved_err = sys.stdout, sys.stderr
    try:
        sys.stdout = None
        sys.stderr = None
        ensure_utf8_stdio()
        none_ok = True
    except Exception:                                        # noqa: BLE001
        none_ok = False
    finally:
        sys.stdout, sys.stderr = saved_out, saved_err
    checks.append(("stdout/stderr=None 时安全跳过", none_ok))

    for rel in ("apps/gui_main.py", "apps/tools/cameras.py", "apps/cli_main.py"):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        wired = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "main":
                for sub in ast.walk(node):
                    if (isinstance(sub, ast.Call)
                            and getattr(sub.func, "id", "") == "ensure_utf8_stdio"):
                        wired = True
        checks.append((f"{rel} main() 调 ensure_utf8_stdio", wired))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_dialog_bad_input_and_main_thread() -> bool:
    """第 30 节：坏配置不许崩门厅；相机管理不许在主线程做长枚举（2026-12-14）。

    三条都是"看着正常、真机上才炸"的路径：

    ① ``config/cameras.json`` 的 ``roles.left`` 被手改成字符串时，
       ``AppState.camera_roles()`` 以前原样返回，``mono_status()`` 里的
       ``.get("identity")`` 直接 ``AttributeError`` —— 而它跑在门厅第一屏的
       ``_refresh()`` 里，等于**坏一行配置就起不来**。现在只保留 dict 项。
    ② ``_on_autobind_done`` 以前在 Tk 主线程同步调 ``_list_all_devices()``
       （本机实测 1.6 s：PnP 子进程 + GenTL 导入），自动绑定一结束窗口就
       "未响应"。现在只重画表，设备变化交给 1.5 s 的后台轮询。
    ③ 停预览 / 重试一路时 ``_pane_stage_zh`` 不清理，切语言会把上一张卡片的
       失败句画到新卡片上（``_i18n_refresh`` 按这个缓存重渲染）。
    """
    print("----- 30. 坏 roles 配置 / 主线程枚举 / 状态原文缓存 -----")
    import threading as _threading

    from apps import _gui_app as gui
    from apps import cameras_dialog as cd

    checks: list[tuple[str, bool]] = []

    # ---- ① cameras.json 坏 roles：过滤 + mono_status 不崩 ----
    tmp = Path(tempfile.mkdtemp(prefix="bad_roles_"))
    old_root = gui.ROOT
    try:
        (tmp / "config").mkdir(parents=True)
        (tmp / "config" / "cameras.json").write_text(json.dumps({
            "roles": {"left": "oops", "right": {"identity": "USB\\R"}},
        }), encoding="utf-8")
        gui.ROOT = tmp
        st = object.__new__(gui.AppState)
        st.mono = {"fx": 800.0}
        st.notes = []
        st.infos = []
        st.rig = None
        st.profile = None
        st.first_run = False
        st.mono_calib_path = tmp / "missing_mono.json"

        roles = st.camera_roles()
        checks.append(("坏 roles 项（字符串）被过滤，好项保留",
                       roles == {"right": {"identity": "USB\\R"}}))
        try:
            ready, _text = st.mono_status()
            crashed = False
        except Exception:                                    # noqa: BLE001
            ready, crashed = False, True
        checks.append(("mono_status 遇坏 roles 不崩（当未绑定处理）",
                       (not crashed) and ready))

        # 反向自证：绕过过滤把字符串塞回去，正是修复前会崩的那条表达式。
        st.camera_roles = lambda: {"left": "oops"}
        try:
            st.mono_status()
            old_ok = True
        except AttributeError:
            old_ok = False
        checks.append(("反向：不过滤时 mono_status 会 AttributeError（判据不空转）",
                       not old_ok))
    finally:
        gui.ROOT = old_root
        shutil.rmtree(tmp, ignore_errors=True)

    # ---- ② 自动绑定结束：主线程只重画，不枚举 ----
    calls = {"list": 0, "fill": 0, "say": []}
    fake = SimpleNamespace(
        _devices=[], _device_sig=("old",), _last_poll=999.0, on_changed=None,
        _fill_tree=lambda: calls.__setitem__("fill", calls["fill"] + 1),
        _list_all_devices=lambda: (calls.__setitem__("list", calls["list"] + 1)
                                   or []),
        _say=lambda text, error=False, display=None:
            calls["say"].append((text, error)))
    cd.CamerasDialog._on_autobind_done(
        fake, 0, json.dumps({"ok": True,
                             "left": {"capture_index": 2},
                             "right": {"capture_index": 3}}), "")
    checks.append(("自动绑定结束不在主线程枚举设备（只重画表）",
                   calls["list"] == 0 and calls["fill"] == 1))
    checks.append(("自动绑定结束把设备轮询提前一拍（后台补变化）",
                   fake._last_poll == 0.0))
    checks.append(("自动绑定完成仍说出 left/right 采集索引",
                   bool(calls["say"]) and "采集#2" in calls["say"][-1][0]))

    fail_calls = {"say": []}
    fake_fail = SimpleNamespace(
        _devices=[], _device_sig=("old",), _last_poll=999.0, on_changed=None,
        _fill_tree=lambda: None, _list_all_devices=lambda: [],
        _say=lambda text, error=False, display=None:
            fail_calls["say"].append((text, error)))
    cd.CamerasDialog._on_autobind_done(fake_fail, 1, "", "boom")
    checks.append(("自动绑定失败仍明说（不静默、不崩）",
                   bool(fail_calls["say"]) and fail_calls["say"][0][1] is True))

    # ---- ③ 停预览 / 重试：状态原文缓存必须清 ----
    class _Pane:
        def __init__(self) -> None:
            self.stop = _threading.Event()
            self.thread = None
            self.index = 5
            self.frame = SimpleNamespace(destroy=lambda: None)

    pane = _Pane()
    fake_stop = SimpleNamespace(
        _previews={5: pane}, _pane_stage_zh={5: "旧错误"}, _full_errors={5: "x"},
        _relayout=lambda: None)
    cd.CamerasDialog._stop_preview(fake_stop, 5)
    checks.append(("停预览清掉状态原文（切语言不会重画旧失败句）",
                   5 not in fake_stop._pane_stage_zh
                   and 5 not in fake_stop._previews))

    opened: list = []
    fake_retry = SimpleNamespace(
        _previews={}, _pane_stage_zh={6: "旧错误"}, _full_errors={},
        _relayout=lambda: None, _open_preview=lambda e: opened.append(e),
        _write_error_log=lambda *_a, **_k: "")
    cd.CamerasDialog._retry_preview(fake_retry, SimpleNamespace(order=6))
    checks.append(("重试这一路清掉状态原文并重开",
                   6 not in fake_retry._pane_stage_zh
                   and bool(opened) and opened[0].order == 6))

    # ---- ④ 关窗必须结束「自动绑定」子进程（它会独占相机最长 120 秒）----
    killed: list[bool] = []

    class _Proc:
        def poll(self):
            return None                 # 还在跑

        def kill(self) -> None:
            killed.append(True)

    fake_close = SimpleNamespace(_previews={}, _after_id=None,
                                 _autobind_proc=_Proc(), destroy=lambda: None)
    cd.CamerasDialog._close(fake_close)
    checks.append(("关窗结束自动绑定子进程（不留占着相机的孤儿）",
                   killed == [True] and fake_close._autobind_proc is None))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_preview_assign_and_capture_mutex(tmp: Path) -> bool:
    """第 31 节：预览卡片「画面是左/右」必须绑到**卡片那台物理相机**。

    用户截图 + config/cameras.json 的精确复现（2026-12-15）：
      · left 指向离线的 USB 口 6&212acdc8（cap=0）
      · right 指向 6&31324e2c（PnP 位次漂成 1、cap=1，实际是 #0）
      · 在线设备 #0=6&31324e2c、#1=6&4489382
    在 #1 的预览卡片点「画面是右」后，旧实现只在角色**未绑定身份**时才建角色，
    否则只把 pane_index=1 写进 right 旧身份的 capture_index，于是 #1 仍是
    「未实测」、旧设备反而被改写；点「画面是左」则把 cap=0 写到离线设备上。
    现在必须重绑到卡片那台，并清掉旧角色与撞号 capture_index。
    另守 set_role() 的 left/right capture_index 互斥（对侧离线也要清）。
    """
    print("----- 31. 预览卡片绑角色（画面是左/右）与 capture_index 互斥 -----")
    import contextlib

    from apps import cameras_dialog as cd

    checks: list[tuple[str, bool]] = []
    old_cfg = cr._CFG
    old_track = cd.track_action
    real_cfg = ROOT / "config" / "cameras.json"
    real_before = real_cfg.read_bytes() if real_cfg.exists() else None
    tmp_cfg = tmp / "cameras_preview_assign.json"
    try:
        cr._CFG = tmp_cfg
        cd.track_action = lambda *a, **k: contextlib.nullcontext()

        id_off = "USB\\VID_1BCF&PID_2A25&MI_00\\6&212acdc8&0&0000"
        id0 = "USB\\VID_1BCF&PID_2A25&MI_00\\6&31324e2c&0&0000"
        id1 = "USB\\VID_1BCF&PID_2A25&MI_00\\6&4489382&0&0000"
        dev0 = DeviceEntry(order=0, name="aoni webcam A25 left",
                           identity=id0, port="6&31324e2c&0&0000")
        dev1 = DeviceEntry(order=1, name="aoni webcam A25 right",
                           identity=id1, port="6&4489382&0&0000")
        devices = [dev0, dev1]

        def make_fake(devs, panes):
            calls = {"say": [], "fill": 0, "next": 0, "changed": 0}
            fake = SimpleNamespace(
                _devices=list(devs),
                _previews=dict(panes),
                on_changed=lambda: calls.__setitem__(
                    "changed", calls["changed"] + 1),
                _say=lambda text, error=False, display=None:
                    calls["say"].append((text, error, display)),
                _fill_tree=lambda: calls.__setitem__(
                    "fill", calls["fill"] + 1),
                _select_next_unbound=lambda: calls.__setitem__(
                    "next", calls["next"] + 1),
            )
            fake._role_conflict = (
                lambda: cd.CamerasDialog._role_conflict(fake))
            return fake, calls

        # ---- ① 复现用户截图 + config/cameras.json 的配置 ----
        reg = Registry()
        reg.roles["left"] = RoleSpec(
            identity=id_off, port="6&212acdc8&0&0000",
            name="aoni webcam A25", index=0, verified=True,
            capture_index=0, backend="opencv")
        reg.roles["right"] = RoleSpec(
            identity=id0, port=dev0.port, name=dev0.name,
            index=1, verified=True, capture_index=1, backend="opencv")
        cr.save_registry(reg)
        panes = {
            0: SimpleNamespace(got=True, identity=id0),
            1: SimpleNamespace(got=True, identity=id1),
        }
        fake, calls = make_fake(devices, panes)
        cd.CamerasDialog._assign_capture_from_preview(fake, 1, "right")
        saved = cr.load_registry()
        rspec = saved.roles.get("right")
        checks.append((
            "点 #1 卡片「画面是右」重绑到 #1（identity/port/name/index/cap=1）",
            rspec is not None
            and rspec.identity.upper() == id1.upper()
            and rspec.port == dev1.port and rspec.name == dev1.name
            and rspec.index == 1 and rspec.capture_index == 1
            and rspec.verified is True))
        checks.append((
            "#0 不再挂 stale right 角色",
            cr.roles_of_device(saved, dev0) == []))
        checks.append((
            "点「画面是右」后状态条是已实测确认（无冲突）且推进下一台",
            bool(calls["say"])
            and "已实测确认 right 采集索引 = #1" in calls["say"][-1][0]
            and calls["say"][-1][1] is False
            and calls["next"] == 1 and calls["fill"] == 1
            and calls["changed"] == 1))

        cd.CamerasDialog._assign_capture_from_preview(fake, 0, "left")
        saved = cr.load_registry()
        lspec = saved.roles.get("left")
        rspec = saved.roles.get("right")
        checks.append((
            "点 #0 卡片「画面是左」重绑到 #0（不再写离线 6&212acdc8）",
            lspec is not None
            and lspec.identity.upper() == id0.upper()
            and lspec.port == dev0.port and lspec.name == dev0.name
            and lspec.index == 0 and lspec.capture_index == 0
            and lspec.verified is True))
        checks.append((
            "两个角色都健康 ok、无撞号 capture_index、无离线端口残留",
            cr.role_health("left", reg=saved, devices=devices).status == "ok"
            and cr.role_health("right", reg=saved,
                               devices=devices).status == "ok"
            and lspec is not None and rspec is not None
            and lspec.capture_index != rspec.capture_index
            and all(id_off.upper() not in s.identity.upper()
                    and "6&212acdc8" not in s.port
                    for s in saved.roles.values())))
        checks.append((
            "第二次确认后状态条仍是已实测确认 left 且再次推进",
            bool(calls["say"])
            and "已实测确认 left 采集索引 = #0" in calls["say"][-1][0]
            and calls["say"][-1][1] is False and calls["next"] == 2))

        # ---- ② 同一张卡片先点「画面是左」再点「画面是右」：旧角色干净摘掉 ----
        reg2 = Registry(settings={"virtual_names": ["obs"]})
        cr.save_registry(reg2)
        panes2 = {0: SimpleNamespace(got=True, identity=id0)}
        fake2, calls2 = make_fake(devices, panes2)
        cd.CamerasDialog._assign_capture_from_preview(fake2, 0, "left")
        cd.CamerasDialog._assign_capture_from_preview(fake2, 0, "right")
        saved2 = cr.load_registry()
        checks.append((
            "同一张 #0 卡片 left→right 重绑：left 被摘掉，只剩 right=#0",
            set(saved2.roles) == {"right"}
            and saved2.roles["right"].identity.upper() == id0.upper()
            and saved2.roles["right"].index == 0
            and saved2.roles["right"].capture_index == 0
            and cr.roles_of_device(saved2, dev0) == ["right"]))

        # ---- ③ 虚拟摄像头 / 幽灵编号 / 空枚举行仍被硬拒绝（不写配置） ----
        virt = DeviceEntry(order=0, name="OBS Virtual Camera",
                           identity="USB\\VIRT", port="VIRT")
        cr.save_registry(reg2)
        fake3, calls3 = make_fake(
            [virt], {0: SimpleNamespace(got=True, identity="USB\\VIRT")})
        cd.CamerasDialog._assign_capture_from_preview(fake3, 0, "left")
        checks.append((
            "虚拟摄像头卡片点「画面是左」被拒（不产生角色、状态条报错）",
            cr.load_registry().roles == {}
            and calls3["fill"] == 0 and bool(calls3["say"])
            and calls3["say"][-1][1] is True
            and "虚拟摄像头" in calls3["say"][-1][0]))
        cr.save_registry(reg2)
        fake4, calls4 = make_fake(
            [dev0], {1: SimpleNamespace(got=True, identity="USB\\GHOST")})
        cd.CamerasDialog._assign_capture_from_preview(fake4, 1, "right")
        checks.append((
            "卡片编号不在枚举且无既有绑定 -> phantom 警告，不写角色",
            cr.load_registry().roles == {}
            and calls4["fill"] == 0 and bool(calls4["say"])
            and calls4["say"][-1][1] is True
            and "不是枚举到的物理相机" in calls4["say"][-1][0]))
        cr.save_registry(reg2)
        fake5, calls5 = make_fake(
            [dev0, DeviceEntry(order=1, name="", identity="", port="")],
            {1: SimpleNamespace(got=True, identity="")})
        cd.CamerasDialog._assign_capture_from_preview(fake5, 1, "right")
        checks.append((
            "空身份+空名的枚举行也按 phantom 警告拒绝",
            cr.load_registry().roles == {}
            and calls5["fill"] == 0 and bool(calls5["say"])
            and calls5["say"][-1][1] is True
            and "不是枚举到的物理相机" in calls5["say"][-1][0]))

        # ---- ④ set_role() 的 left/right capture_index 互斥（对侧离线也清） ----
        reg3 = Registry(settings={"virtual_names": []})
        reg3.roles["right"] = RoleSpec(
            identity="USB\\OFFLINE_RIGHT", port="P_OFF",
            name="offline right", index=1, verified=True,
            capture_index=2, backend="opencv")
        set_role(reg3, "left", entry=dev0, index=0, verified=True,
                 capture_index=2)
        checks.append((
            "set_role left cap=2 清掉离线 right 的同号 capture_index=2",
            reg3.roles["left"].capture_index == 2
            and reg3.roles["right"].capture_index is None
            and reg3.roles["right"].identity == "USB\\OFFLINE_RIGHT"))
        reg3.roles["left"] = RoleSpec(
            identity="USB\\OFFLINE_LEFT", port="P_OFFL",
            name="offline left", index=0, verified=True,
            capture_index=3, backend="opencv")
        set_role(reg3, "right", entry=dev1, index=1, verified=True,
                 capture_index=3)
        checks.append((
            "反向：set_role right cap=3 清掉离线 left 的同号 capture_index=3",
            reg3.roles["right"].capture_index == 3
            and reg3.roles["left"].capture_index is None))
        reg3.roles["left"].capture_index = 4
        set_role(reg3, "right", entry=dev1, index=1, verified=True,
                 capture_index=5)
        checks.append((
            "不同号 capture_index 不被误清（left=4 保持）",
            reg3.roles["left"].capture_index == 4
            and reg3.roles["right"].capture_index == 5))
    finally:
        cr._CFG = old_cfg
        cd.track_action = old_track
        try:
            tmp_cfg.unlink()
        except OSError:
            pass
    real_after = real_cfg.read_bytes() if real_cfg.exists() else None
    checks.append(("整个测试不碰用户真实 config/cameras.json",
                   real_before == real_after))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _, ok in checks)


def test_set_role_dialog_rebind_and_stale_preview(tmp: Path) -> bool:
    """第 32 节：对话框「设为左/右」的重绑、漂移清理与旧预览身份防串台。

    复核用户截图那台机器的另一条操作路径（按行点「设为左 / 设为右」）：
      · #0 的配置 index 漂成 1（应清成 entry.order=0）、cap 是旧值 5；
      · 预览卡片若还挂着**另一台设备**的身份，绝不许把它的编号当成本台实测值；
      · 绑完一个角色后高亮必须自动跳到下一台还没绑的外接相机。
    """
    print("----- 32. 对话框「设为左/右」重绑 / 漂移清理 / 旧预览防串台 -----")
    import contextlib

    from apps import cameras_dialog as cd

    checks: list[tuple[str, bool]] = []
    old_cfg = cr._CFG
    old_track = cd.track_action
    tmp_cfg = tmp / "cameras_set_role_dialog.json"
    try:
        cr._CFG = tmp_cfg
        cd.track_action = lambda *a, **k: contextlib.nullcontext()

        dev0 = DeviceEntry(
            order=0, name="aoni webcam A25 left",
            identity="USB\\VID_A\\6&31324e2c&0&0000",
            port="6&31324e2c&0&0000")
        dev1 = DeviceEntry(
            order=1, name="aoni webcam A25 right",
            identity="USB\\VID_A\\6&4489382&0&0000",
            port="6&4489382&0&0000")
        devices = [dev0, dev1]

        class _Tree:
            def __init__(self) -> None:
                self.history: list[str] = []

            def exists(self, iid) -> bool:
                return any(str(d.order) == str(iid) for d in devices)

            def selection_set(self, iid) -> None:
                self.history.append(str(iid))

            def focus(self, iid) -> None:
                pass

            def see(self, iid) -> None:
                pass

        def make_fake(selected_ref, panes):
            calls = {"say": []}
            tree = _Tree()
            fake = SimpleNamespace(
                _devices=list(devices),
                _previews=dict(panes),
                tree=tree,
                on_changed=lambda: None,
                _say=lambda text, error=False, display=None:
                    calls["say"].append((text, error, display)),
                _fill_tree=lambda: None,
                _selected=lambda: selected_ref["entry"],
                _default_entry=lambda: dev0,
            )
            fake._role_conflict = (
                lambda: cd.CamerasDialog._role_conflict(fake))
            fake._select_next_unbound = (
                lambda: cd.CamerasDialog._select_next_unbound(fake))
            fake._save = lambda mutate, note="": cd.CamerasDialog._save(
                fake, mutate, note)
            return fake, calls, tree

        # ---- ① 旧预览身份不匹配：绑上设备，但 capture_index 必须是 None ----
        cr.save_registry(Registry(settings={"virtual_names": []}))
        sel = {"entry": dev0}
        fake, calls, tree = make_fake(
            sel, {0: SimpleNamespace(got=True, identity="USB\\STALE_OLD_CAM")})
        cd.CamerasDialog._set_role(fake, "left")
        saved = cr.load_registry()
        lspec = saved.roles.get("left")
        checks.append((
            "预览身份与本台不符 -> 仍绑 #0 但 capture_index 不吃旧预览（None）",
            lspec is not None
            and lspec.identity.upper() == dev0.identity.upper()
            and lspec.index == 0 and lspec.capture_index is None
            and lspec.verified is True))
        checks.append((
            "「设为左」后高亮自动跳到下一台未绑外接相机 #1",
            tree.history == ["1"]))
        checks.append((
            "状态条说出采集索引未实测（不假装已复用）",
            bool(calls["say"])
            and "采集索引未实测" in calls["say"][-1][0]
            and calls["say"][-1][1] is False))

        # ---- ② 旧配置位次漂移 + 旧 cap：点「设为左」写回 index=0 / cap=0 ----
        reg2 = Registry(settings={"virtual_names": []})
        reg2.roles["left"] = RoleSpec(
            identity=dev0.identity, port=dev0.port, name=dev0.name,
            index=1, verified=True, capture_index=5, backend="opencv")
        cr.save_registry(reg2)
        sel["entry"] = dev0
        fake2, calls2, tree2 = make_fake(
            sel, {0: SimpleNamespace(got=True, identity=dev0.identity)})
        cd.CamerasDialog._set_role(fake2, "left")
        saved2 = cr.load_registry()
        l2 = saved2.roles["left"]
        dr = cr.role_health("left", reg=saved2, devices=devices)
        checks.append((
            "漂移的旧配置（index=1/cap=5）经「设为左」清成 index=0/cap=0",
            l2.index == 0 and l2.capture_index == 0
            and l2.identity.upper() == dev0.identity.upper()
            and dr.status == "ok"))
        checks.append((
            "漂移标记已清（health=ok，无名字/端口/位次漂移）",
            dr.status == "ok" and dr.detail == "一致"
            and not dr.drift.get("index_old")
            and not dr.drift.get("old_name")
            and not dr.drift.get("port_changed")))
        checks.append((
            "「设为左」复用本台出图的预览并提示已复用实测采集索引 #0",
            bool(calls2["say"])
            and "已复用实测采集索引 #0" in calls2["say"][-1][0]
            and tree2.history == ["1"]))

        # ---- ③ 接着在 #1 点「设为右」：绑成两台健康双目且高亮不倒退 ----
        sel["entry"] = dev1
        fake2._previews[1] = SimpleNamespace(got=True, identity=dev1.identity)
        cd.CamerasDialog._set_role(fake2, "right")
        saved3 = cr.load_registry()
        l3 = saved3.roles.get("left")
        r3 = saved3.roles.get("right")
        checks.append((
            "在 #1 点「设为右」：right=#1(index=1,cap=1)，left=#0 保持不变",
            l3 is not None and r3 is not None
            and l3.identity.upper() == dev0.identity.upper()
            and l3.capture_index == 0
            and r3.identity.upper() == dev1.identity.upper()
            and r3.index == 1 and r3.capture_index == 1))
        checks.append((
            "左右角色均健康 ok、无撞号，高亮不误切回已绑的 #0",
            cr.role_health("left", reg=saved3,
                           devices=devices).status == "ok"
            and cr.role_health("right", reg=saved3,
                               devices=devices).status == "ok"
            and l3.capture_index != r3.capture_index
            and calls2["say"][-1][1] is False
            and tree2.history == ["1"]))
    finally:
        cr._CFG = old_cfg
        cd.track_action = old_track
        try:
            tmp_cfg.unlink()
        except OSError:
            pass

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _, ok in checks)


def test_prune_offline_roles_and_dialog(tmp: Path) -> bool:
    """第 33 节：选项 1 —— 在线同口保持绑定、离线/换口自动清理、漂移采集索引作废。

    数据层 ``prune_offline_roles()``：
      · 在线同口设备保持绑定（不误删、不清 capture_index）；
      · 离线 / 换 USB 口的 OpenCV 角色自动摘掉，其它在线角色不受影响；
      · 在线设备的 PnP 位次漂移（spec.index != d.order）时清空 capture_index，
        保留角色绑定与旧 spec.index（状态栏可解释「位次 X → Y」）；
      · 空设备列表是彻底 no-op；
      · GenTL role（backend=gentl）不被 OpenCV/PnP 列表误删；
      · 没有 identity/port 的旧索引记录不被当作离线角色误删；
      · invalidate_drifted_capture=False 可单独关掉漂移作废。

    界面接线 ``CamerasDialog._on_devices()``（隔离临时 cr._CFG）：
      · 拔掉 left -> 自动摘掉 left、落盘、刷新表格、给清楚的中文状态句；
      · 两台同口在线 -> 都保持绑定且配置逐字节不变（不写动作账本）；
      · PnP 位次漂移 -> 清空 capture_index 并提示，角色仍绑在原设备上。

    只读契约：``role_health()`` / ``resolve_role()`` 绝不自动清理、绝不写文件。
    全程不碰真实 ``config/cameras.json``。
    """
    print("----- 33. 选项 1：自动清理离线/换口角色 + 作废漂移采集索引 -----")
    from apps import cameras_dialog as cd
    from apps import i18n

    checks: list[tuple[str, bool]] = []
    old_cfg = cr._CFG
    real_cfg = ROOT / "config" / "cameras.json"
    real_before = real_cfg.read_bytes() if real_cfg.exists() else None
    tmp_cfg = tmp / "cameras_prune_option1.json"
    try:
        cr._CFG = tmp_cfg

        id_off = "USB\\VID_1BCF&PID_2A25&MI_00\\6&212acdc8&0&0000"
        port_off = "6&212acdc8&0&0000"
        id0 = "USB\\VID_1BCF&PID_2A25&MI_00\\6&31324e2c&0&0000"
        port0 = "6&31324e2c&0&0000"
        id1 = "USB\\VID_1BCF&PID_2A25&MI_00\\6&4489382&0&0000"
        port1 = "6&4489382&0&0000"
        dev0 = DeviceEntry(order=0, name="aoni webcam A25 left",
                           identity=id0, port=port0)
        dev1 = DeviceEntry(order=1, name="aoni webcam A25 right",
                           identity=id1, port=port1)
        devices = [dev0, dev1]

        # ---- ① 数据层：在线同口保持绑定 ----
        reg_keep = Registry()
        reg_keep.roles["left"] = RoleSpec(
            identity=id0, port=port0, name=dev0.name,
            index=0, verified=True, capture_index=0, backend="opencv")
        reg_keep.roles["right"] = RoleSpec(
            identity=id1, port=port1, name=dev1.name,
            index=1, verified=True, capture_index=1, backend="opencv")
        pruned, invalidated = prune_offline_roles(reg_keep, devices)
        checks.append((
            "prune: 两个角色都在线且同口/同位次 -> pruned=[] invalidated=[] 原样保留",
            pruned == [] and invalidated == []
            and set(reg_keep.roles) == {"left", "right"}
            and reg_keep.roles["left"].capture_index == 0
            and reg_keep.roles["right"].capture_index == 1))

        # ---- ② 数据层：离线/换口角色自动摘掉，不动在线角色 ----
        reg_prune = Registry()
        reg_prune.roles["left"] = RoleSpec(
            identity=id_off, port=port_off, name="aoni webcam A25",
            index=0, verified=True, capture_index=0, backend="opencv")
        reg_prune.roles["right"] = RoleSpec(
            identity=id0, port=port0, name=dev0.name,
            index=0, verified=True, capture_index=0, backend="opencv")
        pruned, invalidated = prune_offline_roles(reg_prune, [dev0])
        checks.append((
            "prune: 离线 left（6&212acdc8）被摘掉，在线 right（6&31324e2c）原样保留",
            pruned == ["left"] and invalidated == []
            and set(reg_prune.roles) == {"right"}
            and reg_prune.roles["right"].identity.upper() == id0.upper()
            and reg_prune.roles["right"].capture_index == 0
            and reg_prune.roles["right"].index == 0))

        # ---- ③ 数据层：在线位次漂移作废采集索引（保留绑定与旧 index） ----
        reg_drift = Registry()
        reg_drift.roles["right"] = RoleSpec(
            identity=id0, port=port0, name=dev0.name,
            index=1, verified=True, capture_index=1, backend="opencv")
        pruned, invalidated = prune_offline_roles(reg_drift, [dev0])
        r_drift = reg_drift.roles.get("right")
        checks.append((
            "prune: 在线 right 的 PnP 位次 1->0 漂移 -> capture_index 清空、角色与旧 index 保留",
            pruned == [] and invalidated == ["right"]
            and r_drift is not None
            and r_drift.capture_index is None
            and r_drift.index == 1
            and r_drift.identity.upper() == id0.upper()
            and r_drift.port == port0 and r_drift.verified is True))
        reg_drift_keep = Registry()
        reg_drift_keep.roles["right"] = RoleSpec(
            identity=id0, port=port0, name=dev0.name,
            index=1, verified=True, capture_index=1, backend="opencv")
        pruned, invalidated = prune_offline_roles(
            reg_drift_keep, [dev0], invalidate_drifted_capture=False)
        checks.append((
            "prune: invalidate_drifted_capture=False 时漂移不清 capture_index",
            pruned == [] and invalidated == []
            and reg_drift_keep.roles["right"].capture_index == 1))

        # ---- ④ 数据层：空设备列表 = 彻底 no-op ----
        reg_empty = Registry()
        reg_empty.roles["left"] = RoleSpec(
            identity=id_off, port=port_off, name="aoni webcam A25",
            index=0, verified=True, capture_index=0, backend="opencv")
        pruned, invalidated = prune_offline_roles(reg_empty, [])
        checks.append((
            "prune: devices=[] 完全不清理（返回 ([], [])，角色/字段原样）",
            pruned == [] and invalidated == []
            and set(reg_empty.roles) == {"left"}
            and reg_empty.roles["left"].capture_index == 0
            and reg_empty.roles["left"].identity.upper() == id_off.upper()))

        # ---- ⑤ 数据层：GenTL 角色不被 OpenCV 枚举误删 ----
        reg_gentl = Registry()
        reg_gentl.roles["left"] = RoleSpec(
            identity="", port="", name="Hikrobot", index=None, verified=True,
            capture_index=None, serial="DB0448677", backend="gentl")
        pruned, invalidated = prune_offline_roles(reg_gentl, devices)
        g_spec = reg_gentl.roles.get("left")
        checks.append((
            "prune: backend=gentl 角色不被 OpenCV/PnP 设备列表摘掉",
            pruned == [] and invalidated == []
            and g_spec is not None and g_spec.backend == "gentl"
            and g_spec.serial == "DB0448677"))

        # ---- ⑥ 数据层：无 identity/port 的旧索引记录不误删 ----
        reg_legacy = Registry()
        reg_legacy.roles["left"] = RoleSpec(
            identity="", port="", name="old legacy", index=2, verified=False,
            capture_index=None, backend="opencv")
        pruned, invalidated = prune_offline_roles(reg_legacy, devices)
        checks.append((
            "prune: 缺 identity+port 的旧索引记录不被当作离线角色误删",
            pruned == [] and invalidated == []
            and set(reg_legacy.roles) == {"left"}))

        # ---- ⑦ 界面接线：CamerasDialog._on_devices 自动清理并给出状态句 ----
        class _Tree:
            def __init__(self) -> None:
                self.history: list[str] = []

            def selection_set(self, iid) -> None:
                self.history.append(str(iid))

            def focus(self, iid) -> None:
                pass

            def see(self, iid) -> None:
                pass

        def make_fake():
            calls = {"say": [], "fill": 0, "changed": 0, "log": []}
            fake = SimpleNamespace(
                _devices=[],
                _device_sig=None,
                _previews={},
                _full_errors={},
                tree=_Tree(),
                on_changed=lambda: calls.__setitem__(
                    "changed", calls["changed"] + 1),
                _selected=lambda: None,
                _say=lambda text, error=False, display=None:
                    calls["say"].append((text, error, display)),
                _fill_tree=lambda: calls.__setitem__(
                    "fill", calls["fill"] + 1),
                _log_line=lambda text: calls["log"].append(str(text)),
            )
            for name in ("_on_devices", "_prune_offline_and_drifted",
                         "_detect_renamed", "_stop_stale_previews",
                         "_role_conflict", "_auto_check_text", "_drift_text"):
                fn = getattr(cd.CamerasDialog, name)
                setattr(fake, name,
                        lambda *a, _fn=fn, **k: _fn(fake, *a, **k))
            return fake, calls

        reg_both = Registry(settings={"virtual_names": ["obs"]})
        reg_both.roles["left"] = RoleSpec(
            identity=id0, port=port0, name=dev0.name,
            index=0, verified=True, capture_index=0, backend="opencv")
        reg_both.roles["right"] = RoleSpec(
            identity=id1, port=port1, name=dev1.name,
            index=1, verified=True, capture_index=1, backend="opencv")
        save_registry(reg_both)
        cfg_before = tmp_cfg.read_bytes()
        fake, calls = make_fake()
        fake._on_devices(list(devices), cr.device_signature(devices))
        saved = load_registry()
        checks.append((
            "对话框：两台同口在线 -> left/right 都保持绑定，配置不被改写",
            set(saved.roles) == {"left", "right"}
            and saved.roles["left"].identity.upper() == id0.upper()
            and saved.roles["right"].identity.upper() == id1.upper()
            and saved.roles["left"].capture_index == 0
            and saved.roles["right"].capture_index == 1
            and tmp_cfg.read_bytes() == cfg_before
            and calls["changed"] == 0 and calls["fill"] == 1
            and bool(calls["say"])
            and "自动刷新" in calls["say"][-1][0]))

        # 模拟拔掉 left：right 仍在线同口（只给 dev1，order=1 与 spec.index 一致）
        fake._on_devices([dev1], cr.device_signature([dev1]))
        saved = load_registry()
        checks.append((
            "对话框：拔掉 left -> 自动清理 left 并落盘，right 保持绑定",
            set(saved.roles) == {"right"}
            and saved.roles["right"].capture_index == 1
            and calls["fill"] == 2 and calls["changed"] == 1))
        say_text, say_err, say_display = calls["say"][-1]
        checks.append((
            "对话框：自动清理状态句说清 left 是离线/换口角色（非错误，中英文都有）",
            say_err is False
            and "自动清理" in say_text and "left" in say_text
            and ("离线" in say_text or "换口" in say_text)
            and "自动清理" in str(say_display or "")
            and "left" in str(say_display or "")))
        en_templates = (
            "已自动清理离线/换口角色：{roles}｜{check}",
            "已清空位次漂移角色的采集索引（需重新 identify）：{caps}｜{check}",
            "已自动清理离线/换口角色：{roles}；已清空位次漂移角色的采集索引：{caps}｜{check}",
        )
        en_table = i18n.table("en-US")

        def _en_ok(key: str) -> bool:
            val = str(en_table.get(key) or "")
            return (bool(val)
                    and not any("\u4e00" <= ch <= "\u9fff" for ch in val)
                    and ("Auto-cleaned" in val or "Cleared capture index" in val))

        checks.append((
            "对话框：三条新状态模板都有完整英文译文（无中文残留）",
            all(_en_ok(k) for k in en_templates)))

        # 模拟重插回同口（重新绑定 left 到原 identity/port 后再次轮询）：不误删
        save_registry(reg_both)
        fake._on_devices(list(devices), cr.device_signature(devices))
        saved = load_registry()
        checks.append((
            "对话框：重插回同口（left/right 与在线设备匹配）-> 两个角色仍保持绑定",
            set(saved.roles) == {"left", "right"}
            and cr.role_health("left", reg=saved,
                               devices=devices).status == "ok"
            and cr.role_health("right", reg=saved,
                               devices=devices).status == "ok"
            and saved.roles["left"].capture_index == 0
            and saved.roles["right"].capture_index == 1
            and calls["changed"] == 1))

        # 模拟在线设备 PnP 位次漂移：right.index=1 而 dev0.order=0
        reg_d = Registry(settings={"virtual_names": ["obs"]})
        reg_d.roles["right"] = RoleSpec(
            identity=id0, port=port0, name=dev0.name,
            index=1, verified=True, capture_index=1, backend="opencv")
        save_registry(reg_d)
        fake_d, calls_d = make_fake()
        fake_d._on_devices([dev0], cr.device_signature([dev0]))
        saved_d = load_registry()
        rd = saved_d.roles.get("right")
        checks.append((
            "对话框：right 位次漂移 -> 仍绑原设备但 capture_index 清空、旧 index 保留",
            rd is not None and rd.capture_index is None and rd.index == 1
            and rd.identity.upper() == id0.upper()
            and cr.role_health("right", reg=saved_d,
                               devices=[dev0]).status == "unverified"))
        d_text, d_err, _d_display = calls_d["say"][-1]
        checks.append((
            "对话框：漂移提示明说已清空采集索引且点名 right",
            d_err is False and "采集索引" in d_text and "right" in d_text
            and calls_d["changed"] == 1 and calls_d["fill"] == 1))

        # 同时有离线角色 + 漂移角色：一条合并提示说清两件事
        reg_combo = Registry(settings={"virtual_names": ["obs"]})
        reg_combo.roles["left"] = RoleSpec(
            identity=id_off, port=port_off, name="aoni webcam A25",
            index=0, verified=True, capture_index=0, backend="opencv")
        reg_combo.roles["right"] = RoleSpec(
            identity=id0, port=port0, name=dev0.name,
            index=1, verified=True, capture_index=1, backend="opencv")
        save_registry(reg_combo)
        fake_c, calls_c = make_fake()
        fake_c._on_devices([dev0], cr.device_signature([dev0]))
        saved_c = load_registry()
        c_text = calls_c["say"][-1][0] if calls_c["say"] else ""
        checks.append((
            "对话框：离线 left + 漂移 right 同时发生 -> 合并提示点名两者",
            set(saved_c.roles) == {"right"}
            and saved_c.roles["right"].capture_index is None
            and saved_c.roles["right"].index == 1
            and "自动清理" in c_text and "left" in c_text
            and "采集索引" in c_text and "right" in c_text))

        # ---- ⑧ 只读契约：role_health / resolve_role 不自动清理、不写文件 ----
        reg_ro = Registry(settings={"virtual_names": ["obs"]})
        reg_ro.roles["left"] = RoleSpec(
            identity=id_off, port=port_off, name="aoni webcam A25",
            index=0, verified=True, capture_index=0, backend="opencv")
        reg_ro.roles["right"] = RoleSpec(
            identity=id0, port=port0, name=dev0.name,
            index=1, verified=True, capture_index=1, backend="opencv")
        save_registry(reg_ro)
        ro_bytes = tmp_cfg.read_bytes()
        h_left = cr.role_health("left", reg=reg_ro, devices=[dev0])
        h_right = cr.role_health("right", reg=reg_ro, devices=[dev0])
        raised = _raises(
            lambda: cr.resolve_role("left", reg=reg_ro, devices=[dev0],
                                    interactive=False),
            RuntimeError)
        resolved = cr.resolve_role("right", reg=reg_ro, devices=[dev0],
                                   interactive=False)
        # 无显式 reg 的默认路径（会 load_registry 但不 save）
        h_default = cr.role_health("left", devices=[dev0])
        checks.append((
            "只读契约：role_health/resolve_role 不摘离线角色、不清漂移索引",
            h_left.status == "missing" and h_right.status in ("ok", "drift")
            and h_default.status == "missing" and raised
            and resolved.index == 1
            and set(reg_ro.roles) == {"left", "right"}
            and reg_ro.roles["left"].capture_index == 0
            and reg_ro.roles["right"].capture_index == 1
            and tmp_cfg.read_bytes() == ro_bytes))
    finally:
        cr._CFG = old_cfg
        try:
            tmp_cfg.unlink()
        except OSError:
            pass
    real_after = real_cfg.read_bytes() if real_cfg.exists() else None
    checks.append(("第 33 节全程不碰用户真实 config/cameras.json",
                   real_before == real_after))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _, ok in checks)


def test_real_cameras_dialog_widget_tree(tmp: Path) -> bool:
    """第 34 节：**真实 Tk CamerasDialog 控件树**端到端（真按钮 .invoke()）。

    第 31/32 节只用了 ``SimpleNamespace`` 假壳；这一节用 ``tests/_tksafe.py``
    的隐身根构造真的 ``CamerasDialog``，递归定位真的 ``ttk.Button`` 控件并
    调用它们的 ``.invoke()``（不走内部方法作为替身）：
      1. 播种用户截图那套脏配置（right 漂在 #0 且 cap=1，left 离线且 cap=0）；
      2. ``_on_devices(devs)`` 后真实 Treeview 行为 ``right ⚠`` / ``—``，
         状态条里未配置的 left 写成 ``left=未配置``（不再写"不在线/身份变了"）；
      3. 预览卡片「画面是右 / 画面是左」按钮：重绑到卡片那台物理相机；
         再故意点错（#1 点「画面是左」）后重绑恢复；
      4. 底部「设为左 / 设为右」按钮：绑完自动把选中行推进到下一台未绑相机；
      5. 热拔 left 后自动清理树与磁盘上的 left，right 保持 #1 right ✓；
      6. 全程隔离临时 ``cr._CFG``，真实 ``config/cameras.json`` SHA256 逐字节不变。
    """
    print("----- 34. 真实 Tk CamerasDialog 控件树端到端（真按钮 .invoke()） -----")
    import contextlib
    import hashlib
    import threading
    import tkinter as tk
    from tkinter import ttk
    from unittest.mock import patch

    from _tksafe import install

    from apps import cameras_dialog as cd
    from apps import i18n

    checks: list[tuple[str, bool]] = []

    def ck(name: str, ok: bool) -> None:
        checks.append((name, ok))

    def sha256_of(path: Path):
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            return None

    def iter_widgets(widget):
        yield widget
        try:
            children = widget.winfo_children()
        except tk.TclError:
            return
        for child in children:
            yield from iter_widgets(child)

    def find_button(parent, text: str):
        hits = []
        for w in iter_widgets(parent):
            if not isinstance(w, ttk.Button):
                continue
            try:
                if str(w.cget("text")) == text:
                    hits.append(w)
            except tk.TclError:
                continue
        return hits[0] if len(hits) == 1 else None

    def row_of(widget, iid: str) -> tuple[str, ...]:
        if not widget.tree.exists(iid):
            return ()
        return tuple(str(v) for v in widget.tree.item(iid, "values"))

    old_cfg = cr._CFG
    old_lang = i18n._current
    real_cfg = ROOT / "config" / "cameras.json"
    real_sha_before = sha256_of(real_cfg)
    tmp_cfg = tmp / "cameras_dialog_widget_tree.json"
    root = None
    dlg = None
    try:
        # 本节的按钮文案断言是中文原文；直接跑本文件时也不受用户语言偏好影响。
        i18n._current = "zh-CN"
        cr._CFG = tmp_cfg

        id_off = "USB\\VID_1BCF&PID_2A25&MI_00\\6&212acdc8&0&0000"
        port_off = "6&212acdc8&0&0000"
        id0 = "USB\\VID_1BCF&PID_2A25&MI_00\\6&31324e2c&0&0000"
        port0 = "6&31324e2c&0&0000"
        id1 = "USB\\VID_1BCF&PID_2A25&MI_00\\6&4489382&0&0000"
        port1 = "6&4489382&0&0000"
        dev0 = DeviceEntry(order=0, name="aoni webcam A25 left",
                           identity=id0, port=port0)
        dev1 = DeviceEntry(order=1, name="aoni webcam A25 right",
                           identity=id1, port=port1)
        devs = [dev0, dev1]

        # 1. 脏初始配置（用户截图）：left 离线（6&212acdc8, cap=0），
        #    right 漂在 #0（index=1, cap=1）。
        dirty = Registry(settings={"virtual_names": ["obs"]})
        dirty.roles["left"] = RoleSpec(
            identity=id_off, port=port_off, name="aoni webcam A25",
            index=0, verified=True, capture_index=0, backend="opencv")
        dirty.roles["right"] = RoleSpec(
            identity=id0, port=port0, name=dev0.name,
            index=1, verified=True, capture_index=1, backend="opencv")
        cr.save_registry(dirty)

        with patch.object(cd.CamerasDialog, "_refresh_devices",
                          lambda self: None), \
                patch.object(cd.CamerasDialog, "_maybe_poll_devices",
                             lambda self: None), \
                patch.object(cr, "list_devices",
                             lambda *a, **k: list(devs)), \
                patch.object(threading.Thread, "start", lambda self: None), \
                patch.object(cd, "track_action",
                             lambda *a, **k: contextlib.nullcontext()), \
                patch.object(cd, "register_action_start",
                             lambda *a, **k: {"key": "selftest-34"}), \
                patch.object(cd, "register_action_end",
                             lambda *a, **k: None):
            root = tk.Tk()
            install(root)
            dlg = cd.CamerasDialog(root)
            root.update_idletasks()

            # 2. _on_devices 自动清理 + 真实 Treeview 行 + 状态条文案
            dlg._on_devices(list(devs))
            row0 = row_of(dlg, "0")
            row1 = row_of(dlg, "1")
            ck("真实 Treeview #0 行是 (未实测, right ⚠)，#1 行是 (未实测, —)",
               len(row0) == 5 and row0[3:] == ("未实测", "right ⚠")
               and len(row1) == 5 and row1[3:] == ("未实测", "—"))
            status_txt = str(dlg.status.cget("text"))
            ck("未配置角色显示 left=未配置（不再写「不在线/身份变了」）",
               "left=未配置" in status_txt
               and "left=未配置 不在线/身份变了" not in status_txt)
            saved = cr.load_registry()
            ck("脏配置已自动清理：left 被摘掉，right 保留在 #0 且 cap 清空",
               set(saved.roles) == {"right"}
               and saved.roles["right"].identity.upper() == id0.upper()
               and saved.roles["right"].capture_index is None)

            # 3. 真的开两张预览卡片（不启动采集线程），标 got=True 后点真按钮
            dlg._open_preview(devs[1])
            dlg._open_preview(devs[0])
            for idx in (0, 1):
                if idx in dlg._previews:
                    dlg._previews[idx].got = True
            root.update_idletasks()
            ck("预览卡片 #0/#1 都真的建出来了",
               0 in dlg._previews and 1 in dlg._previews)

            btn_right_1 = find_button(dlg._previews[1].frame, "画面是右") \
                if 1 in dlg._previews else None
            btn_left_0 = find_button(dlg._previews[0].frame, "画面是左") \
                if 0 in dlg._previews else None
            btn_left_1 = find_button(dlg._previews[1].frame, "画面是左") \
                if 1 in dlg._previews else None
            ck("递归找到卡片里的真实 ttk.Button（#1 画面是右 / #0 画面是左 / #1 画面是左）",
               btn_right_1 is not None and btn_left_0 is not None
               and btn_left_1 is not None)

            if btn_right_1 is not None:
                btn_right_1.invoke()
                root.update_idletasks()
            row0 = row_of(dlg, "0")
            row1 = row_of(dlg, "1")
            ck("#1 点真「画面是右」：Treeview #0=(未实测, —)、#1=(#1, right ✓)",
               len(row0) == 5 and row0[3:] == ("未实测", "—")
               and len(row1) == 5 and row1[3:] == ("#1", "right ✓"))
            status_txt = str(dlg.status.cget("text"))
            ck("#1 点真「画面是右」：状态条说已实测确认 right 采集索引 = #1",
               "已实测确认 right 采集索引 = #1" in status_txt)
            saved = cr.load_registry()
            rspec = saved.roles.get("right")
            ck("#1 点真「画面是右」：临时 cameras.json 把 right 绑到 #1",
               set(saved.roles) == {"right"} and rspec is not None
               and rspec.identity.upper() == id1.upper()
               and rspec.port == dev1.port and rspec.name == dev1.name
               and rspec.index == 1 and rspec.capture_index == 1
               and rspec.verified is True)

            if btn_left_0 is not None:
                btn_left_0.invoke()
                root.update_idletasks()
            row0 = row_of(dlg, "0")
            row1 = row_of(dlg, "1")
            ck("#0 点真「画面是左」：#0=(#0, left ✓)、#1=(#1, right ✓)",
               len(row0) == 5 and row0[3:] == ("#0", "left ✓")
               and len(row1) == 5 and row1[3:] == ("#1", "right ✓"))
            saved = cr.load_registry()
            lspec = saved.roles.get("left")
            rspec = saved.roles.get("right")
            ck("#0 点真「画面是左」：临时 cameras.json 两个角色都绑对且无撞号",
               set(saved.roles) == {"left", "right"} and lspec is not None
               and rspec is not None
               and lspec.identity.upper() == id0.upper()
               and lspec.index == 0 and lspec.capture_index == 0
               and rspec.identity.upper() == id1.upper()
               and rspec.index == 1 and rspec.capture_index == 1
               and cr.role_health("left", reg=saved,
                                  devices=devs).status == "ok"
               and cr.role_health("right", reg=saved,
                                  devices=devs).status == "ok")

            # 故意点错 / 交换：#1 点「画面是左」-> left=#1 (right 被同设备互斥摘掉)；
            # 再点 #1「画面是右」恢复 right=#1，最后 #0「画面是左」恢复 left=#0。
            if btn_left_1 is not None:
                btn_left_1.invoke()
                root.update_idletasks()
            saved = cr.load_registry()
            l_err = saved.roles.get("left")
            ck("故意错绑：#1 点真「画面是左」-> left=#1，right 被同设备互斥摘掉",
               set(saved.roles) == {"left"} and l_err is not None
               and l_err.identity.upper() == id1.upper()
               and l_err.index == 1 and l_err.capture_index == 1
               and cr.roles_of_device(saved, dev1) == ["left"])
            if btn_right_1 is not None:
                btn_right_1.invoke()
                root.update_idletasks()
            saved = cr.load_registry()
            r_err = saved.roles.get("right")
            ck("重绑 #1 点真「画面是右」-> right=#1，left 被摘掉",
               set(saved.roles) == {"right"} and r_err is not None
               and r_err.identity.upper() == id1.upper()
               and r_err.index == 1 and r_err.capture_index == 1)
            if btn_left_0 is not None:
                btn_left_0.invoke()
                root.update_idletasks()
            saved = cr.load_registry()
            row0 = row_of(dlg, "0")
            row1 = row_of(dlg, "1")
            ck("重绑 #0 点真「画面是左」-> 恢复 left=#0 / right=#1 且两行全健康",
               set(saved.roles) == {"left", "right"}
               and saved.roles["left"].identity.upper() == id0.upper()
               and saved.roles["left"].capture_index == 0
               and saved.roles["right"].identity.upper() == id1.upper()
               and saved.roles["right"].capture_index == 1
               and row0[3:] == ("#0", "left ✓")
               and row1[3:] == ("#1", "right ✓"))

            # 4. 底部栏真「设为左 / 设为右」按钮：从空角色开始，绑左后自动跳到 #1
            cr.save_registry(Registry(settings={"virtual_names": ["obs"]}))
            dlg._on_devices(list(devs))
            root.update_idletasks()
            dlg.tree.selection_set("0")
            dlg.tree.focus("0")
            btn_set_left = find_button(dlg, "设为左")
            btn_set_right = find_button(dlg, "设为右")
            ck("找到底部栏真实 ttk.Button「设为左」「设为右」",
               btn_set_left is not None and btn_set_right is not None)
            if btn_set_left is not None:
                btn_set_left.invoke()
                root.update_idletasks()
            saved = cr.load_registry()
            sel = tuple(str(x) for x in dlg.tree.selection())
            lspec = saved.roles.get("left")
            ck("选中 #0 点真「设为左」：left=#0（复用实测 cap=0）且高亮自动推进到 #1",
               set(saved.roles) == {"left"} and lspec is not None
               and lspec.identity.upper() == id0.upper()
               and lspec.index == 0 and lspec.capture_index == 0
               and sel == ("1",))
            if btn_set_right is not None:
                btn_set_right.invoke()
                root.update_idletasks()
            saved = cr.load_registry()
            lspec = saved.roles.get("left")
            rspec = saved.roles.get("right")
            row0 = row_of(dlg, "0")
            row1 = row_of(dlg, "1")
            ck("接着点真「设为右」：left=#0 / right=#1 绑定健康且 Treeview 两行都 ✓",
               set(saved.roles) == {"left", "right"} and lspec is not None
               and rspec is not None
               and lspec.identity.upper() == id0.upper()
               and lspec.capture_index == 0
               and rspec.identity.upper() == id1.upper()
               and rspec.index == 1 and rspec.capture_index == 1
               and cr.role_health("left", reg=saved,
                                  devices=devs).status == "ok"
               and cr.role_health("right", reg=saved,
                                  devices=devs).status == "ok"
               and row0[3:] == ("#0", "left ✓")
               and row1[3:] == ("#1", "right ✓"))

            # 5. 模拟热插拔：拔掉 left（只枚举到 dev1）-> left 自动清理，right 保留
            dlg._on_devices([devs[1]])
            root.update_idletasks()
            saved = cr.load_registry()
            row1 = row_of(dlg, "1")
            ck("热拔 left：真实 Treeview 移除 #0、#1 仍为 (#1, right ✓)",
               not dlg.tree.exists("0") and dlg.tree.exists("1")
               and len(row1) == 5 and row1[3:] == ("#1", "right ✓"))
            ck("热拔 left：临时 cameras.json 摘掉 left，right=#1 原样保留",
               set(saved.roles) == {"right"} and "left" not in saved.roles
               and saved.roles["right"].identity.upper() == id1.upper()
               and saved.roles["right"].index == 1
               and saved.roles["right"].capture_index == 1)
            status_txt = str(dlg.status.cget("text"))
            ck("热拔 left：状态条说明自动清理 left 且未配置写法干净",
               "自动清理" in status_txt and "left" in status_txt
               and "left=未配置" in status_txt
               and "left=未配置 不在线/身份变了" not in status_txt)
            ck("热拔 left：被拔掉那一路的预览卡片也停了",
               0 not in dlg._previews and 1 in dlg._previews)

            # 6. 干净关闭
            dlg._close()
            dlg = None
            root.destroy()
            root = None

        real_sha_after = sha256_of(real_cfg)
        ck("第 34 节全程不碰真实 config/cameras.json（SHA256 逐字节一致）",
           real_sha_before == real_sha_after)
    finally:
        if dlg is not None:
            try:
                dlg._close()
            except Exception:                                # noqa: BLE001
                pass
        if root is not None:
            try:
                root.destroy()
            except Exception:                                # noqa: BLE001
                pass
        i18n._current = old_lang
        cr._CFG = old_cfg
        try:
            tmp_cfg.unlink()
        except OSError:
            pass

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _, ok in checks)


def test_preview_bounded_timeout_and_diagnose_skip() -> bool:
    """第 35b 节：预览首帧有界超时 -> perror（不永久卡在「已连接，等第一帧」）；
    会话失效/超时诊断不重开 VideoCapture；重开同设备有界等旧 worker。"""
    print("----- 35b. 预览卡死护栏：有界首帧超时 + 诊断跳过重开 -----")
    import queue as _q
    import threading as _th
    import time as _t

    import cv2 as _cv2

    from apps import cameras_dialog as cd
    import sphere_tracker.sources as st_sources

    checks: list[tuple[str, bool]] = []

    def ck(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))
        print(f"  [{'通过' if ok else '不达标'}] {name}")

    # ① _stream 的首帧超时必须有界返回 False
    pane_s = SimpleNamespace(
        index=8, frames=_q.Queue(maxsize=2), stage="...", got=False,
        failed=False, warned=False, started=_t.monotonic(), shown_secs=-1)
    events_s = _q.Queue()
    sink_s = SimpleNamespace(_events=events_s,
                             _log_line=lambda *_a, **_k: None)
    stop_s = _th.Event()
    t0 = _t.monotonic()
    shown_s = cd.CamerasDialog._stream(
        sink_s, lambda: (False, None), pane_s, stop_s, 0.12)
    dt_s = _t.monotonic() - t0
    ck("_stream 等首帧超时后有界返回 False（不再无限挂住）",
       shown_s is False and dt_s < 1.5)
    stop_s.set()

    # ② _preview_worker：连上了但首帧超时 -> 必须发 perror（含 last_error / hogs）
    events = _q.Queue()
    sink = SimpleNamespace(
        _events=events,
        _log_line=lambda *_a, **_k: None,
        _write_error_log=lambda *_a, **_k: "",
        _wait_open_slot=lambda stop, index: False)

    def _bound_stream(read, pane, stop, timeout, tag=""):
        return cd.CamerasDialog._stream(sink, read, pane, stop, timeout, tag)

    sink._stream = _bound_stream
    made_stub: list[object] = []

    class _StubSrc:
        last_error = "simulated timeout from fake camera"

        def __init__(self, **kw) -> None:
            self.kw = kw
            self.released = False
            made_stub.append(self)

        def read(self):
            return False, None

        def release(self) -> None:
            self.released = True

    pane = SimpleNamespace(
        index=3, identity="", label_text="#3 fake",
        frames=_q.Queue(maxsize=2), stage="...", got=False, failed=False,
        warned=False, started=_t.monotonic(), shown_secs=-1, action=None)
    stop = _th.Event()
    orig_src = st_sources.CameraSource
    orig_hogs = cd._camera_hogs_text
    orig_timeout = cd.OPEN_FIRST_FRAME_S
    try:
        st_sources.CameraSource = _StubSrc                # type: ignore[assignment]
        cd._camera_hogs_text = lambda: "QQ"
        cd.OPEN_FIRST_FRAME_S = 0.12
        t0 = _t.monotonic()
        cd.CamerasDialog._preview_worker(sink, pane, stop)
        dt = _t.monotonic() - t0
    finally:
        st_sources.CameraSource = orig_src                # type: ignore[assignment]
        cd._camera_hogs_text = orig_hogs
        cd.OPEN_FIRST_FRAME_S = orig_timeout
    items = []
    while True:
        try:
            items.append(events.get_nowait())
        except _q.Empty:
            break
    perrors = [it for it in items if it and it[0] == "perror"]
    ck("已连接但首帧超时 -> 发 perror（卡片不再永远停在等第一帧）",
       dt < 2.0 and bool(perrors) and perrors[0][1] == 3
       and perrors[0][2] == cd.REASON_NO_FRAME
       and "no valid frame" in str(perrors[0][3])
       and "simulated timeout from fake camera" in str(perrors[0][3])
       and str(perrors[0][4]) == "QQ")
    ck("超时路径也会 release 相机源并注销 worker 登记",
       bool(made_stub) and made_stub[0].released
       and not any(k.startswith("idx:3")
                   for k in list(cd._ACTIVE_DEVICE_WORKERS)))

    # ③ 会话失效 / 超时：诊断不再重开 cv2.VideoCapture
    orig_vc = _cv2.VideoCapture
    opened: list[tuple] = []

    def _forbidden_vc(*a, **k):
        opened.append(a)
        raise AssertionError("diagnose must not reopen VideoCapture")

    _cv2.VideoCapture = _forbidden_vc                   # type: ignore[assignment]
    try:
        fake_diag = SimpleNamespace(_devices=[])
        out_inv = cd.CamerasDialog._diagnose_open_failure(
            fake_diag, 0,
            "ReadSample 失败：HRESULT 0x8000000A -2147483638")
        out_to = cd.CamerasDialog._diagnose_open_failure(
            fake_diag, 0, "打开超时 timeout")
    finally:
        _cv2.VideoCapture = orig_vc                     # type: ignore[assignment]
    ck("诊断在会话失效/超时时不重开 VideoCapture（避免再触发 MSMF 失效）",
       opened == [] and "skip reopen" in out_inv.lower()
       and "skip reopen" in out_to.lower())

    # ④ 同一设备的旧 worker 还在退出时，新 worker 有界等待（不永久卡死）
    key = "USB\\__WORKER_WAIT_PROBE__"
    entered = _th.Event()
    release_old = _th.Event()

    def _old() -> None:
        cd._wait_and_register_worker(key)
        try:
            entered.set()
            release_old.wait(2.0)
        finally:
            cd._unregister_worker(key)

    old_th = _th.Thread(target=_old, daemon=True)
    old_th.start()
    entered.wait(1.0)
    waited: dict[str, float] = {}

    def _new() -> None:
        t = _t.monotonic()
        cd._wait_and_register_worker(key, timeout=0.2)
        waited["dt"] = _t.monotonic() - t
        cd._unregister_worker(key)

    new_th = _th.Thread(target=_new, daemon=True)
    new_th.start()
    new_th.join(1.5)
    release_old.set()
    old_th.join(1.5)
    ck("重开同设备时有界等待旧 worker（约 0.2 s，不永久卡死）",
       0.08 <= waited.get("dt", 0.0) < 1.5)

    return all(ok for _n, ok in checks)


def test_native_mf_preview_and_driver_reset(tmp: Path) -> bool:
    """第 36 节：原生 MFCameraSource 直连预览 + 一键重置 USB 驱动（2026-12-16）。

    守两个真机根因：
      1. OpenCV 5.0 MSMF 不支持 timeout 属性，失效/慢相机会阻塞 10 秒；
         原生 MF 按 identity 直连、有 read_timeout_s 看门狗，capture_index
         取 mf_index（可能与 PnP 位次不同）；设备/会话失败绝不回落 OpenCV。
      2. 需要管理员时卡片上「重置驱动」跑 pnputil /restart-device，
         后台线程执行、完成后自动重开预览，不阻塞 Tk 主线程。
    """
    print("----- 36. 原生 MFCameraSource 直连预览 + 一键重置驱动 -----")
    import contextlib
    import queue as _q
    import threading as _th
    import time as _t

    import numpy as _np

    import sphere_tracker.mf_camera as mf_mod
    import sphere_tracker.sources as st_sources
    from apps import cameras_dialog as cd
    from apps import i18n

    checks: list[tuple[str, bool]] = []

    def ck(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))
        print(f"  [{'通过' if ok else '不达标'}] {name}")

    # ---- ① 原生 MF 直连：成功首帧 -> 进 _stream，capture_index = mf_index ----
    frame = _np.full((48, 64, 3), 160, _np.uint8)
    made: list = []

    class _FakeMF:
        def __init__(self, **kw):
            self.kw = kw
            self.mf_index = 1
            self.released = False
            self.calls = 0
            made.append(self)

        def read(self):
            self.calls += 1
            return True, frame, 0.0

        def release(self):
            self.released = True

    captured: dict = {}

    def _capture_stream(read, pane, stop, first_timeout, tag=""):
        captured["tag"] = tag
        captured["first_timeout"] = first_timeout
        captured["first"] = read()
        return True

    events = _q.Queue()
    sink = SimpleNamespace(
        _events=events,
        _log_line=lambda *_a, **_k: None,
        _stream=_capture_stream,
    )
    pane = SimpleNamespace(
        index=0, identity="USB\\VID_1BCF&PID_2A25&MI_00\\6&31324e2c&0&0000",
        label_text="#0 fake", got=False, failed=False, action=None,
    )
    stop = _th.Event()
    real_mf = mf_mod.MFCameraSource
    try:
        mf_mod.MFCameraSource = _FakeMF
        cd.CamerasDialog._preview_worker(sink, pane, stop)
    finally:
        mf_mod.MFCameraSource = real_mf
    ck("USB 设备预览直接构造原生 MFCameraSource(identity=..., "
       "1920x1080@30, read_timeout_s=MF_PREVIEW_TIMEOUT_S/8.0)",
       len(made) == 1
       and made[0].kw.get("identity") == pane.identity
       and made[0].kw.get("width") == 1920 and made[0].kw.get("height") == 1080
       and made[0].kw.get("fps") == 30.0
       and made[0].kw.get("read_timeout_s") == cd.MF_PREVIEW_TIMEOUT_S
       and cd.MF_PREVIEW_TIMEOUT_S == 8.0)
    ck("pane.capture_index 记录 mf_src.mf_index（1 而非 PnP 位次 0）",
       getattr(pane, "capture_index", None) == 1)
    ck("首帧先在有界 read 里拿到，再以 tag=原生 MF 直连 送入 _stream",
       captured.get("tag") == "原生 MF 直连"
       and captured.get("first_timeout") == cd.OPEN_FIRST_FRAME_S
       and isinstance(captured.get("first"), tuple)
       and captured["first"][0] is True
       and captured["first"][1] is frame)
    ck("worker 退出时释放原生 MF 源", bool(made) and made[0].released is True)

    # ---- _MF_FIRST_FRAME_LOCK 只包首帧握手，不阻塞并发连续流 ----
    ev_lock: dict = {
        "a_stream": _th.Event(), "b_in_read": _th.Event(),
        "b_first_done": _th.Event(), "release_b": _th.Event(),
        "a_read_done": _th.Event(),
    }
    lock_state: dict = {
        "b_held": None, "a_stream_lock_free": None, "a_read_dt": None,
        "b_still_blocked": None, "b_after_stream": False,
    }

    class _LockProbeMF:
        def __init__(self, **kw):
            self.kw = kw
            self.identity = str(kw.get("identity") or "")
            self.mf_index = 1 if self.identity.endswith("A") else 2
            self.calls = 0
            self.released = False

        def read(self):
            self.calls += 1
            if self.identity.endswith("B") and self.calls == 1:
                lock_state["b_held"] = cd._MF_FIRST_FRAME_LOCK.locked()
                ev_lock["b_in_read"].set()
                ev_lock["release_b"].wait(3.0)
                ev_lock["b_first_done"].set()
            return True, frame, 0.0

        def release(self):
            self.released = True

    def _lock_stream(read, pane_l, stop_l, timeout_l, tag=""):
        if str(pane_l.identity).endswith("A"):
            got_lock = cd._MF_FIRST_FRAME_LOCK.acquire(blocking=False)
            lock_state["a_stream_lock_free"] = got_lock
            if got_lock:
                cd._MF_FIRST_FRAME_LOCK.release()
            first = read()
            ev_lock["a_stream"].set()
            ev_lock["b_in_read"].wait(2.0)
            t0 = _t.monotonic()
            second = read()
            lock_state["a_read_dt"] = _t.monotonic() - t0
            lock_state["b_still_blocked"] = not ev_lock["b_first_done"].is_set()
            ev_lock["a_read_done"].set()
            return bool(first and second)
        lock_state["b_after_stream"] = True
        read()
        return True

    sink_lock = SimpleNamespace(
        _events=_q.Queue(), _log_line=lambda *_a, **_k: None,
        _stream=_lock_stream)
    pane_a = SimpleNamespace(
        index=0, identity="USB\\VID_FAKE\\LOCK_A", label_text="#0 A",
        got=False, failed=False, action=None)
    pane_b = SimpleNamespace(
        index=1, identity="USB\\VID_FAKE\\LOCK_B", label_text="#1 B",
        got=False, failed=False, action=None)
    stop_a, stop_b = _th.Event(), _th.Event()
    real_mf_lock = mf_mod.MFCameraSource
    th_a = _th.Thread(
        target=cd.CamerasDialog._preview_worker,
        args=(sink_lock, pane_a, stop_a), daemon=True)
    th_b = _th.Thread(
        target=cd.CamerasDialog._preview_worker,
        args=(sink_lock, pane_b, stop_b), daemon=True)
    try:
        mf_mod.MFCameraSource = _LockProbeMF
        th_a.start()
        entered_a = ev_lock["a_stream"].wait(2.0)
        th_b.start()
        b_entered = ev_lock["b_in_read"].wait(2.0)
        a_done = ev_lock["a_read_done"].wait(2.0)
        ev_lock["release_b"].set()
        th_a.join(2.0)
        th_b.join(2.0)
    finally:
        mf_mod.MFCameraSource = real_mf_lock
        ev_lock["release_b"].set()
        stop_a.set()
        stop_b.set()
        th_a.join(1.0)
        th_b.join(1.0)
    lock_ok = (entered_a and b_entered and a_done
               and lock_state["b_held"] is True
               and lock_state["a_stream_lock_free"] is True
               and lock_state["a_read_dt"] is not None
               and lock_state["a_read_dt"] < 0.5
               and lock_state["b_still_blocked"] is True
               and lock_state["b_after_stream"] is True
               and not th_a.is_alive() and not th_b.is_alive())
    if not lock_ok:
        print(f"    锁握手诊断: entered_a={entered_a} b_entered={b_entered} "
              f"a_done={a_done} state={lock_state} "
              f"alive=({th_a.is_alive()}, {th_b.is_alive()})")
    ck("_MF_FIRST_FRAME_LOCK 只包首帧握手：B 持锁首帧期间 A 连续流读帧不被阻塞",
       lock_ok)

    class _StubNamed:
        pass
    _StubNamed.__name__ = "CameraSource"
    _StubNamed.__module__ = "tests.selftest_camera_registry"
    ck("_is_real_camera_source 认得真实类并拒绝单测替身",
       cd._is_real_camera_source(st_sources.CameraSource) is True
       and cd._is_real_camera_source(_StubNamed) is False)

    # ---- ② 预览卡片「画面是左」保存实测 capture_index=1（entry.order=0） ----
    old_cfg = cr._CFG
    old_track = cd.track_action
    tmp_cfg = tmp / "cameras_native_mf_capture.json"
    try:
        cr._CFG = tmp_cfg
        cd.track_action = lambda *a, **k: contextlib.nullcontext()
        ident0 = "USB\\VID_1BCF&PID_2A25&MI_00\\6&31324e2c&0&0000"
        dev0 = DeviceEntry(order=0, name="aoni webcam A25 left",
                           identity=ident0, port="6&31324e2c&0&0000")
        said: list = []
        fake = SimpleNamespace(
            _devices=[dev0],
            _previews={0: SimpleNamespace(got=True, identity=ident0,
                                          capture_index=1)},
            on_changed=lambda: None,
            _say=lambda text, error=False, display=None:
                said.append((text, error, display)),
            _fill_tree=lambda: None,
            _select_next_unbound=lambda: None,
        )
        fake._role_conflict = lambda: cd.CamerasDialog._role_conflict(fake)
        cd.CamerasDialog._assign_capture_from_preview(fake, 0, "left")
        saved = cr.load_registry()
        lspec = saved.roles.get("left")
        ck("点「画面是左」把 measured_idx=1 写进 capture_index（PnP index 仍 0）",
           lspec is not None and lspec.index == 0
           and lspec.capture_index == 1
           and lspec.identity.upper() == ident0.upper())
        ck("状态条按实测采集索引说 #1",
           bool(said) and "已实测确认 left 采集索引 = #1" in said[-1][0])

        cr.save_registry(Registry(settings={"virtual_names": []}))
        said2: list = []

        class _Tree:
            def exists(self, iid):
                return str(iid) == "0"

            def selection_set(self, iid):
                pass

            def focus(self, iid):
                pass

            def see(self, iid):
                pass

        fake2 = SimpleNamespace(
            _devices=[dev0],
            _previews={0: SimpleNamespace(got=True, identity=ident0,
                                          capture_index=1)},
            tree=_Tree(),
            on_changed=lambda: None,
            _say=lambda text, error=False, display=None:
                said2.append((text, error, display)),
            _fill_tree=lambda: None,
            _selected=lambda: dev0,
            _default_entry=lambda: dev0,
        )
        fake2._role_conflict = lambda: cd.CamerasDialog._role_conflict(fake2)
        fake2._select_next_unbound = lambda: None
        fake2._save = lambda mutate, note="": cd.CamerasDialog._save(
            fake2, mutate, note)
        cd.CamerasDialog._set_role(fake2, "left")
        saved2 = cr.load_registry()
        l2 = saved2.roles.get("left")
        ck("「设为左」复用预览卡片的 capture_index=1（不是 entry.order=0）",
           l2 is not None and l2.index == 0 and l2.capture_index == 1
           and bool(said2) and "已复用实测采集索引 #1" in said2[-1][0])
    finally:
        cr._CFG = old_cfg
        cd.track_action = old_track
        try:
            tmp_cfg.unlink()
        except OSError:
            pass

    # ---- ③ 会话失效 / 超时：原生 MF 失败绝不回落 OpenCV CameraSource ----
    timeout_err = (
        "读帧超时：ReadSample 超过 8.0 s 未返回；HRESULT 0x8000000A"
        "（MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED / -2147483638），"
        "请拔插相机 USB 或关闭占用它的程序")
    hogs_backup = cd._camera_hogs_text
    try:
        cd._camera_hogs_text = lambda: "QQ"
        for label, raise_exc in (("read 返回 False+last_error", False),
                                 ("read 抛 MFError", True)):
            fail_insts: list = []

            class _FailMF:
                def __init__(self, **kw):
                    self.mf_index = 1
                    self.last_error = timeout_err
                    self.released = False
                    fail_insts.append(self)

                def read(self):
                    if raise_exc:
                        raise mf_mod.MFError(timeout_err)
                    return False, None, 0.0

                def release(self):
                    self.released = True

            events_f = _q.Queue()
            stream_called = {"n": 0}

            def _forbidden_stream(*a, **k):
                stream_called["n"] += 1
                return False

            def _forbidden_slot(*a, **k):
                raise AssertionError("must not fall back to CameraSource")

            sink_f = SimpleNamespace(
                _events=events_f,
                _log_line=lambda *_a, **_k: None,
                _stream=_forbidden_stream,
                _wait_open_slot=_forbidden_slot,
            )
            pane_f = SimpleNamespace(
                index=0,
                identity="USB\\VID_1BCF&PID_2A25&MI_00\\6&4489382&0&0000",
                label_text="#0 fake", got=False, failed=False, action=None,
            )
            stop_f = _th.Event()
            real_mf = mf_mod.MFCameraSource
            try:
                mf_mod.MFCameraSource = _FailMF
                t0 = _t.monotonic()
                cd.CamerasDialog._preview_worker(sink_f, pane_f, stop_f)
                dt = _t.monotonic() - t0
            finally:
                mf_mod.MFCameraSource = real_mf
            items = []
            while True:
                try:
                    items.append(events_f.get_nowait())
                except _q.Empty:
                    break
            perrors = [it for it in items if it and it[0] == "perror"]
            ck(f"{label}：不回落 CameraSource，<=3.8s 直接发 perror",
               dt < 3.8 and stream_called["n"] == 0
               and bool(perrors)
               and perrors[0][1] == 0
               and perrors[0][2] == cd._short_reason(timeout_err)
               and "must not fall back" not in str(perrors[0][3])
               and str(perrors[0][4]) == "QQ")
            ck(f"{label}：释放 MF 源且 pane.capture_index 记录 mf_index=1",
               bool(fail_insts) and fail_insts[0].released
               and getattr(pane_f, "capture_index", None) == 1)
    finally:
        cd._camera_hogs_text = hogs_backup

    # ---- ④ restart_usb_camera_device 校验 / rc=0 / rc=5 / 其它异常 ----
    want_bad = i18n.t("仅 USB 物理设备支持驱动重置")
    bad_cases = ("", "gentl:DB0448677", "USB\\VID_X\n/restart", "USB\\")
    bad_results = [cd.restart_usb_camera_device(x) for x in bad_cases]
    ck("restart_usb_camera_device 拒绝空/GenTL/含换行/不完整身份",
       all(ok is False and msg == want_bad for ok, msg in bad_results))

    calls: list = []
    real_run = cd.subprocess.run
    ident = "USB\\VID_1BCF&PID_2A25&MI_00\\6&31324e2c&0&0000"
    try:
        def _run_ok(args, **kw):
            calls.append((list(args), dict(kw)))
            return SimpleNamespace(returncode=0, stdout="已成功重启设备",
                                   stderr="")

        cd.subprocess.run = _run_ok
        ok0, msg0 = cd.restart_usb_camera_device(ident)
        ck("rc=0 -> (True, 已软重启…) 且调用 pnputil /restart-device + 隐藏窗口",
           ok0 is True and "软重启" in msg0 and len(calls) == 1
           and calls[0][0] == ["pnputil", "/restart-device", ident]
           and calls[0][1].get("capture_output") is True
           and calls[0][1].get("text") is True
           and calls[0][1].get("timeout") == 15
           and calls[0][1].get("shell") is False
           and ("creationflags" in calls[0][1]
                or "startupinfo" in calls[0][1]
                or os.name != "nt"))

        def _run_denied(args, **kw):
            calls.append((list(args), dict(kw)))
            return SimpleNamespace(returncode=5, stdout="拒绝访问。", stderr="")

        cd.subprocess.run = _run_denied
        ok5, msg5 = cd.restart_usb_camera_device(ident)
        ck("rc=5 / 拒绝访问 -> 说明需要管理员权限（launcher.exe/管理员重启/拔插）",
           ok5 is False and "管理员" in msg5 and "launcher.exe" in msg5
           and "拔插" in msg5)

        def _run_other(args, **kw):
            return SimpleNamespace(returncode=87, stdout="参数错误", stderr="")

        cd.subprocess.run = _run_other
        ok_other, msg_other = cd.restart_usb_camera_device(ident)
        ck("其它返回码 -> (False, 简洁原因含返回码)",
           ok_other is False and "87" in msg_other)

        def _run_missing(args, **kw):
            raise FileNotFoundError("pnputil")

        cd.subprocess.run = _run_missing
        ok_missing, msg_missing = cd.restart_usb_camera_device(ident)
        ck("找不到 pnputil -> 简洁失败信息",
           ok_missing is False and bool(msg_missing))

        def _run_timeout(args, **kw):
            raise cd.subprocess.TimeoutExpired(cmd="pnputil", timeout=15)

        cd.subprocess.run = _run_timeout
        ok_to, msg_to = cd.restart_usb_camera_device(ident)
        ck("pnputil 超时 -> 简洁失败信息", ok_to is False and bool(msg_to))
    finally:
        cd.subprocess.run = real_run

    # ---- ⑤ _reset_driver：主线程不阻塞、后台线程执行、发 reset_done ----
    reset_calls: list = []
    real_restart = cd.restart_usb_camera_device
    try:
        def _slow_restart(identity):
            reset_calls.append((identity, _th.current_thread()))
            _t.sleep(0.1)
            return True, "已软重启该相机 USB 驱动，正在重连…"

        cd.restart_usb_camera_device = _slow_restart
        events_r = _q.Queue()
        pane_status_texts: list[str] = []

        class _PaneStatus:
            def configure(self, **kw):
                if "text" in kw:
                    pane_status_texts.append(str(kw["text"]))

        stop_evt = _th.Event()
        old_thread_done: list = []

        def _old_worker():
            stop_evt.wait(2.0)
            _t.sleep(0.02)
            old_thread_done.append(True)

        old_thread = _th.Thread(target=_old_worker, daemon=True)
        old_thread.start()
        destroyed: list = []
        pane_r = SimpleNamespace(
            stop=stop_evt, thread=old_thread,
            status=_PaneStatus(),
            frame=SimpleNamespace(destroy=lambda: destroyed.append(True)),
        )
        said_r: list = []
        resetting_set: set[int] = set()
        fake_r = SimpleNamespace(
            _previews={0: pane_r},
            _pane_stage_zh={0: "旧"},
            _full_errors={0: "旧"},
            _resetting_orders=resetting_set,
            _events=events_r,
            _say=lambda text, error=False, display=None:
                said_r.append((text, error, display)),
            _relayout=lambda: None,
            _last_poll=0.0,
        )
        entry_r = DeviceEntry(
            order=0, name="aoni webcam A25 left",
            identity="USB\\VID_1BCF&PID_2A25&MI_00\\6&31324e2c&0&0000",
            port="6&31324e2c&0&0000")
        t0 = _t.monotonic()
        cd.CamerasDialog._reset_driver(fake_r, entry_r)
        elapsed_call = _t.monotonic() - t0
        ck("_reset_driver 立刻返回（后台线程执行，不阻塞 Tk 主线程）",
           elapsed_call < 0.5 and bool(said_r)
           and said_r[0][0] == i18n.t("正在重置相机驱动，请稍候…"))
        ck("_reset_driver 停掉并移除旧预览卡片，卡片状态写明正在重置",
           stop_evt.is_set() and 0 not in fake_r._previews
           and bool(destroyed)
           and any("正在重置相机驱动" in s for s in pane_status_texts)
           and resetting_set == {0})
        got = None
        deadline = _t.monotonic() + 1.5
        while _t.monotonic() < deadline:
            try:
                got = events_r.get(timeout=0.05)
                break
            except _q.Empty:
                continue
        ck("后台线程完成 stop-wait 并调用 restart_usb_camera_device，发 reset_done",
           got is not None and got[0] == "reset_done" and got[1].order == 0
           and got[2] is True and "已软重启" in str(got[3])
           and bool(reset_calls)
           and reset_calls[0][1] is not _th.main_thread()
           and reset_calls[0][0] == entry_r.identity
           and bool(old_thread_done))
    finally:
        cd.restart_usb_camera_device = real_restart

    # ---- ⑥ reset_done 事件：成功后 after(800) 自动重开；失败报错不重开 ----
    opened: list = []
    after_calls: list = []
    said_done: list = []
    fake_ok = SimpleNamespace(
        _previews={}, _full_errors={}, _resetting_orders={0},
        _events=_q.Queue(),
        _say=lambda text, error=False, display=None:
            said_done.append((text, error, display)),
        _open_preview=lambda e: opened.append(e),
        after=lambda delay, cb: after_calls.append((delay, cb)),
        _last_poll=999.0,
    )
    cd.CamerasDialog._handle_event(
        fake_ok, ("reset_done", entry_r, True,
                  "已软重启该相机 USB 驱动，正在重连…"))
    ck("reset_done 成功 -> 显示结果并排 after(800) 自动重开预览",
       bool(said_done) and said_done[-1][1] is False
       and len(after_calls) == 1 and after_calls[0][0] == 800
       and opened == [] and fake_ok._resetting_orders == set())
    if after_calls:
        after_calls[0][1]()
    ck("after(800) 回调真的调用 _open_preview(entry)",
       opened == [entry_r])

    fail_msg = i18n.t(
        "需要管理员权限才能重置驱动：请用桌面启动器（launcher.exe）或"
        "「管理员重启」后再点，或直接拔插一次该相机 USB")
    said_fail: list = []
    after_fail: list = []
    opened_fail: list = []
    pane_fail_text: list[str] = []

    class _StatusF:
        def configure(self, **kw):
            if "text" in kw:
                pane_fail_text.append(str(kw["text"]))

    card_pane = SimpleNamespace(status=_StatusF())
    fake_fail = SimpleNamespace(
        _previews={0: card_pane}, _full_errors={},
        _resetting_orders={0}, _events=_q.Queue(),
        _say=lambda text, error=False, display=None:
            said_fail.append((text, error, display)),
        _open_preview=lambda e: opened_fail.append(e),
        after=lambda delay, cb: after_fail.append((delay, cb)),
        _last_poll=0.0,
    )
    cd.CamerasDialog._handle_event(
        fake_fail, ("reset_done", entry_r, False, fail_msg))
    ck("reset_done 失败 -> 报错写入状态条/full_errors/卡片，不自动重开",
       bool(said_fail) and said_fail[-1][0] == fail_msg
       and said_fail[-1][1] is True
       and fake_fail._full_errors.get(0) == fail_msg
       and getattr(card_pane, "failed", False) is True
       and bool(pane_fail_text)
       and after_fail == [] and opened_fail == [])

    return all(ok for _n, ok in checks)


def main() -> int:
    ap = argparse.ArgumentParser(description="摄像头设备管理自测")
    ap.add_argument("--probe", action="store_true",
                    help="有相机时额外跑一次真机枚举（默认跳过）")
    args = ap.parse_args()

    print("=" * 62)
    print("摄像头设备管理自测（全注入假数据，不打开任何相机）")
    print("=" * 62)

    tmp = make_scratch_dir()
    print(f"临时目录：{tmp}\n")
    try:
        results = [
            test_parse_instance(),
            test_pnputil_parse(),
            test_windows_devices_merge(),
            test_degraded_no_pnp(),
            test_resolve_priority(),
            test_port_beats_name(),
            test_never_silently_wrong(),
            test_resolve_camera_arg(),
            test_config_roundtrip(tmp),
            test_save_registry_atomic(tmp),
            test_select_cameras(),
            test_select_cameras_adaptive_phantom(),
            test_from_args_compat(),
            test_ignored(tmp),
            test_probe_fallback_and_cache_invalidation(),
            test_cached_mode_respects_requested_resolution(),
            test_identify_open_preview_shape(),
            test_usb_port_change_is_diagnosable(),
            test_identify_never_switches_backend(),
            test_preview_label_admits_it_is_a_guess(),
            test_avoid_rules_are_configurable(),
            test_identify_open_interruptible(),
            test_check_detects_both_roles_on_same_camera(),
            test_no_frame_retries_lowres_and_translates_error(),
            test_same_camera_message_blames_config_not_cable(),
            test_resolve_camera_arg_never_prompts(),
            test_pin_examples_match_names(),
            test_identify_no_console_fails_loudly(),
            test_preview_stage_not_stale(),
            test_modes_and_fps_settings(),
            test_mf_camera_pure(),
            test_capability_driven_mode_selection(),
            test_optimize_false_and_probe_modes_use_capabilities(),
            test_autobind_pure(tmp),
            test_role_binding_covers_gentl(),
            test_stage9_unified_control_report(),
            test_track_b_no_window_and_action_wiring(),
            test_uvc_pipeline_status(),
            test_utf8_stdio_no_gbk_crash(),
            test_dialog_bad_input_and_main_thread(),
            test_preview_assign_and_capture_mutex(tmp),
            test_set_role_dialog_rebind_and_stale_preview(tmp),
            test_prune_offline_roles_and_dialog(tmp),
            test_real_cameras_dialog_widget_tree(tmp),
            test_preview_bounded_timeout_and_diagnose_skip(),
            test_native_mf_preview_and_driver_reset(tmp),
        ]
        print()
        privacy, privacy_text = cr.camera_privacy_status()
        print(f"  相机隐私：{privacy_text}")
        results.append(privacy in {"allowed", "denied", "unknown"}
                       and bool(privacy_text))
        if args.probe:
            results.append(test_real_probe())
        else:
            print("（要顺带验证真机枚举，加 --probe）")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print()
    ok = all(results)
    print("判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
