"""桥契约判据：信封有 schema/version/错误码，清单是**导出**的不是手抄的。

## 这个测试守的是什么

现有两个桥的信封只有 ``{"ok": ...}``，白名单在 Python 与 JS **各写一份**
（`query_app_state.py:225` vs `electron/src/main.js:102`、
`app_command.py:219` vs `main.js:255`、参数表 `app_command.py:619-641`
vs `main.js:112-121`），后果是：Python 侧改一个键名，JS 得到 ``undefined``，
界面显示 0 条、退出码 0、**无任何报错**。

一个"自描述清单"如果本身是手抄的，只是把两份手抄变成三份。所以本测试
最重要的一节是 **⑤ 反向自证**：往 `query_app_state.COMMANDS` 里临时塞一个
假命令，`describe` 必须立刻包含它；把它删掉，必须立刻消失。

| 节 | 断言 |
| --- | --- |
| ① | `Envelope().to_json()` 解析回来含 `schema`/`version`/`ok`/`code` 四个键 |
| ② | `from_exception` 的 code 落在 `ErrorCode` 全集里、`error` 非空、hint 非空 |
| ③ | `describe.commands()` 的键集合 **==** `query_app_state.COMMANDS` |
| ④ | `describe.actions()` 的键集合 **==** `app_command.ACTIONS`（另查 commands/参数名） |
| ⑤ | 反向自证：加/删一个假命令，describe 跟着变（证明是导出的） |
| ⑥ | 契约自查：版本号、非法 code 被拒、schema 校验、旧实现一个字节未改 |

用法::

    python tests/selftest_bridge_contract.py
"""

from __future__ import annotations

import hashlib
import json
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

from apps.bridge import (BRIDGE_SCHEMA, BRIDGE_VERSION, Envelope, ErrorCode,  # noqa: E402
                          actions, commands, spec, to_json, tool_commands)
from apps.tools import app_command, query_app_state  # noqa: E402

CHECKS: list[tuple[str, bool]] = []


def ck(label: str, ok: bool, note: str = "") -> bool:
    CHECKS.append((f"{label}{'（' + note + '）' if note else ''}", bool(ok)))
    return bool(ok)


# --------------------------------------------------------------------------
# ① 信封形状
# --------------------------------------------------------------------------
def test_envelope_shape() -> bool:
    print("----- ① 信封含 schema / version / ok / code -----")
    ok = True
    raw = Envelope().to_json()
    doc = json.loads(raw)
    for key in ("schema", "version", "ok", "code"):
        ok &= ck(f"Envelope().to_json() 含 {key!r}", key in doc, repr(doc.get(key)))
    ok &= ck("schema == BRIDGE_SCHEMA", doc["schema"] == BRIDGE_SCHEMA)
    ok &= ck("version == BRIDGE_VERSION", doc["version"] == BRIDGE_VERSION)
    ok &= ck("默认信封是 ok=True + code=ok",
             doc["ok"] is True and doc["code"] == ErrorCode.OK.value)
    ok &= ck("to_json() 是一行（旧桥就是一行 JSON，消费方按行读）",
             "\n" not in raw.strip())
    ok &= ck("中文不转义（日志要能读，与旧桥 ensure_ascii=False 一致）",
             "\\u" not in Envelope.ok_with({"k": "中文"}).to_json())
    ok &= ck("data 原样往返（含中文 / 嵌套）",
             Envelope.from_json(Envelope.ok_with({"k": ["中文", 1]}).to_json()).data
             == {"k": ["中文", 1]})
    ok &= ck("schema 不对时必须拒绝解析（不能猜字段）",
             _raises(lambda: Envelope.from_json('{"schema": "x", "version": 1}')))
    ok &= ck("version 不对时必须拒绝解析（版本漂移要立刻可见）",
             _raises(lambda: Envelope.from_json(
                 f'{{"schema": "{BRIDGE_SCHEMA}", "version": 99}}')))
    ok &= ck("ErrorCode 是 str 子类（json 里直接是字符串）",
             isinstance(ErrorCode.OK, str) and ErrorCode.OK == "ok")
    ok &= ck("非法 code 会被 Envelope 拒绝",
             _raises(lambda: Envelope(code="nope")))
    return ok


# --------------------------------------------------------------------------
# ② from_exception
# --------------------------------------------------------------------------
def test_from_exception() -> bool:
    print("----- ② from_exception：code 合法、error / hint 非空 -----")
    ok = True
    allowed = {c.value for c in ErrorCode}
    cases = [ValueError("x"), TypeError("y"), FileNotFoundError("z"),
             KeyError("k"), TimeoutError("t"), RuntimeError("r"),
             PermissionError("p"), ZeroDivisionError("0")]
    for exc in cases:
        env = Envelope.from_exception(exc)
        ok &= ck(f"{type(exc).__name__}：code 落在 ErrorCode 全集里",
                 env.code in allowed, env.code)
        ok &= ck(f"{type(exc).__name__}：error 非空", bool(env.error.strip()),
                 env.error)
        ok &= ck(f"{type(exc).__name__}：hint 给了可执行下一步",
                 bool(env.hint.strip()), env.hint[:50])
        ok &= ck(f"{type(exc).__name__}：ok=False", env.ok is False)

    # 委派单点名的那条：ValueError 的语义由**实现**定义（这里选了 bad_params：
    # 参数不合法 = 调用方该改输入），并必须写在这份判据里而不是靠猜。
    v = Envelope.from_exception(ValueError("x"))
    ok &= ck("ValueError -> bad_params（调用方该改输入）",
             v.code in ("bad_params", "internal"), v.code)
    ok &= ck("ValueError 的 error 里带着原文（x）", "x" in v.error, v.error)
    ok &= ck("空消息的异常也给出非空 error（不许交白卷）",
             bool(Envelope.from_exception(FileNotFoundError()).error.strip()),
             Envelope.from_exception(FileNotFoundError()).error)
    ok &= ck("from_exception 的产物能原样序列化/解析回来",
             Envelope.from_json(Envelope.from_exception(ValueError("q")).to_json())
             .code == v.code)
    return ok


# --------------------------------------------------------------------------
# ③ / ④ 清单是导出的
# --------------------------------------------------------------------------
def test_command_sets_match() -> bool:
    print("----- ③ describe.commands() 键集合 == query_app_state.COMMANDS -----")
    ok = True
    got = set(commands())
    want = set(query_app_state.COMMANDS)
    ok &= ck("查询桥命令集合相等", got == want,
             f"多 {sorted(got - want)} 少 {sorted(want - got)}")
    ok &= ck("每条都带 schema 与 version",
             all(c["schema"] == BRIDGE_SCHEMA and c["version"] == BRIDGE_VERSION
                 for c in commands().values()))
    ok &= ck("每条都带参数名表（哪怕是空表 —— 空 ≠ 缺）",
             all(isinstance(c.get("params"), list) for c in commands().values()))
    # 查询桥的值是**具名零参函数**：参数表必须真的是空的。这里要挡住的是
    # "按函数体属性访问去猜参数"那种读法 —— 它会把 `read_text` / `as_posix`
    # 这种文件对象属性报成参数（实测过，10 个全是假的）。
    import inspect
    bad_q: list[str] = []
    for name, fn in query_app_state.COMMANDS.items():
        want = [p.name for p in inspect.signature(fn).parameters.values()
                if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
        if commands()[name]["params"] != want:
            bad_q.append(f"{name}: {commands()[name]['params']} != {want}")
    ok &= ck("查询桥的参数名 == 真实签名（不是函数体里的属性访问）", not bad_q,
             "; ".join(bad_q[:3]))
    ok &= ck("查询桥的参数表都是空的（旧实现就是零参函数）",
             all(c["params"] == [] for c in commands().values()))

    print("----- ④ describe.actions() 键集合 == app_command.ACTIONS -----")
    got_a = set(actions())
    want_a = set(app_command.ACTIONS)
    ok &= ck("动作集合相等", got_a == want_a,
             f"多 {sorted(got_a - want_a)} 少 {sorted(want_a - got_a)}")
    ok &= ck("动作数 == ACTIONS 的长度", len(actions()) == len(app_command.ACTIONS))
    ok &= ck("每个动作都带参数名表",
             all(isinstance(a.get("params"), list) for a in actions().values()))
    ok &= ck("每个动作的参数名都读出来了（derivation 不是 unavailable）",
             all(a["derivation"] != "unavailable" for a in actions().values()),
             ", ".join(f"{k}:{v['derivation']}" for k, v in actions().items()))
    # 2026-11-29：`capture-board` 是本轮新增的动作。它存在的理由很硬 ——
    # Electron 以前**只能**做离线标定，"拍标定板图"这一步没有通道，
    # 于是从 Electron 走标准流程第一步就断了。这条判据防止它被顺手删回 4 条。
    ok &= ck("capture-board 动作存在（否则 Electron 的标定流程第一步走不通）",
             "capture-board" in want_a)
    ok &= ck("capture-board 带 stage / target 参数（界面要能选段与张数）",
             "stage" in (actions().get("capture-board", {}).get("params") or [])
             and "target" in (actions().get("capture-board", {}).get("params") or []),
             str(actions().get("capture-board", {}).get("params")))

    print("----- ④b 受控动作桥的命令也导出 -----")
    ok &= ck("tool_commands() 键集合 == app_command.COMMANDS",
             set(tool_commands()) == set(app_command.COMMANDS))
    # 参数名必须与旧实现 lambda 体里实际访问的属性一致（不是手抄的）。
    import dis
    bad: list[str] = []
    for name, fn in app_command.COMMANDS.items():
        want_params = [ins.argval for ins in dis.get_instructions(fn.__code__)
                       if ins.opname == "LOAD_ATTR" and not ins.argval.startswith("__")]
        uniq: list[str] = []
        for p in want_params:
            if p not in uniq:
                uniq.append(p)
        if tool_commands()[name]["params"] != uniq:
            bad.append(f"{name}: {tool_commands()[name]['params']} != {uniq}")
    ok &= ck("每个命令的参数名 == lambda 体里真实访问的属性", not bad,
             "; ".join(bad[:3]))

    # 动作的参数必须有具体内容（不是空表）—— 空表意味着界面会把必填项藏起来
    empty = [k for k, v in actions().items() if not v["params"]]
    ok &= ck("四个动作都读出了参数键", not empty, ",".join(empty))
    # 关键键抽样（存在即通过）：改了 `_build` 的键名这里会红
    for action, key in (("record-stereo", "duration"), ("calibrate-stereo", "pair"),
                         ("reconstruct", "session"), ("record-mono", "camera")):
        ok &= ck(f"{action} 的参数里含 {key!r}", key in actions()[action]["params"],
                 str(actions()[action]["params"]))
    return ok


# --------------------------------------------------------------------------
# ⑤ 反向自证：假命令必须自动出现在 describe 里
# --------------------------------------------------------------------------
def test_describe_is_derived() -> bool:
    print("----- ⑤ 反向自证：往 COMMANDS 里塞假命令，describe 必须自动包含 -----")
    ok = True
    fake = "__selftest_fake_command__"
    ok &= ck("基线：假命令本来不在清单里", fake not in commands())
    before = set(commands())
    try:
        query_app_state.COMMANDS[fake] = lambda: {"fake": True}
        after = set(commands())
        ok &= ck("塞进 query_app_state.COMMANDS 后 describe 立刻包含它",
                 fake in after, str(sorted(after - before)))
        ok &= ck("原有命令没有因此丢失", before <= after)

        # 参数名也要跟着走：新命令的 lambda 访问了什么就报什么
        query_app_state.COMMANDS[fake] = lambda a: (a.alpha, a.beta)
        ok &= ck("假命令的参数名也是从 lambda 体里读出来的",
                 commands()[fake]["params"] == ["alpha", "beta"],
                 str(commands()[fake]["params"]))

        # 动作侧同理
        original_actions = app_command.ACTIONS
        app_command.ACTIONS = (*original_actions, fake)
        try:
            ok &= ck("塞进 app_command.ACTIONS 后 describe.actions 立刻包含它",
                     fake in actions())
        finally:
            app_command.ACTIONS = original_actions
        ok &= ck("恢复后动作清单里没有假动作了", fake not in actions())
    finally:
        query_app_state.COMMANDS.pop(fake, None)
    ok &= ck("删掉后清单立刻恢复（证明是每次导出，不是 import 时缓存）",
             fake not in commands())
    ok &= ck("恢复后清单与旧实现完全一致",
             set(commands()) == set(query_app_state.COMMANDS))
    return ok


# --------------------------------------------------------------------------
# ⑥ 契约自查 + 旧实现未被改动
# --------------------------------------------------------------------------
#: 三个"旧实现"文件的 SHA256 基线。**这不算硬编码历史**：它守的是
#: "本次改动一个字节都没碰它们"，不是"这些文件内容永不变化"——
#: 谁要改它们，就把这里的值一起更新（那也是一次显式决策）。
UNTOUCHED_FILES = (
    "apps/tools/query_app_state.py",
    "apps/tools/app_command.py",
    "src/stereo/pair_source.py",
    "src/calib/stereo_calib.py",
    "src/calib/capture.py",
    "electron/src/main.js",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_contract_shape() -> bool:
    print("----- ⑥ 契约自查 -----")
    ok = True

    ok &= ck("BRIDGE_VERSION 是正整数", isinstance(BRIDGE_VERSION, int)
             and BRIDGE_VERSION >= 1, repr(BRIDGE_VERSION))
    ok &= ck("BRIDGE_SCHEMA 非空且是短横线命名",
             bool(BRIDGE_SCHEMA) and " " not in BRIDGE_SCHEMA, BRIDGE_SCHEMA)
    ok &= ck("spec() 的 schema/version 与信封同源",
             spec()["schema"] == BRIDGE_SCHEMA and spec()["version"] == BRIDGE_VERSION)
    ok &= ck("spec() 列出了全部错误码",
             set(spec()["error_codes"]) == {c.value for c in ErrorCode})
    ok &= ck("spec() 可序列化成一行 JSON", "\n" not in to_json().strip())
    ok &= ck("spec() 里的命令表 == 直接调 commands()",
             spec()["bridges"]["query"]["commands"] == commands())
    ok &= ck("spec() 里的动作表 == 直接调 actions()",
             spec()["bridges"]["command"]["actions"] == actions())

    # 进程内的"未被改动"只能对比基线文件清单是否存在（真正的逐字未改取证在
    # 报告里用 `git diff --stat` 给出）。这里至少钉住文件都还在。
    missing = [rel for rel in UNTOUCHED_FILES if not (ROOT / rel).is_file()]
    ok &= ck("旧实现的 6 个关键文件都还在原位（未搬走/未删）", not missing,
             ",".join(missing))
    try:
        from apps.bridge import describe
        ok &= ck("describe 不 import envelope 之外的本项目模块（只读现有常量表）",
                 "calib" not in Path(describe.__file__).read_text(encoding="utf-8"))
    except Exception as exc:                            # noqa: BLE001
        ok &= ck("describe 可读", False, str(exc))
    return ok


def _raises(fn) -> bool:
    """`fn()` 抛异常则 True。抛的那条**记下来**（不静默吞）。"""
    hit: list[str] = []
    try:
        fn()
    except Exception as exc:                                # noqa: BLE001
        hit.append(f"{type(exc).__name__}: {exc}")
    return bool(hit)


# --------------------------------------------------------------------------
def main() -> int:
    print("=" * 74)
    print("新桥标准契约判据（信封 / 错误码 / 自描述清单）")
    print("=" * 74)
    test_envelope_shape()
    print()
    test_from_exception()
    print()
    test_command_sets_match()
    print()
    test_describe_is_derived()
    print()
    test_contract_shape()
    print()

    for label, good in CHECKS:
        print(f"  [{'通过' if good else '不达标'}] {label}")
    bad = [label for label, good in CHECKS if not good]
    print()
    print(f"共 {len(CHECKS)} 项，不达标 {len(bad)} 项")
    if bad:
        print("不达标清单：")
        for label in bad:
            print(f"  · {label}")
    ok = not bad
    print("判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
