"""判据：文档声称的值必须等于代码实际的值（B-25）。

## 为什么这个判据必须有反向自证

A–D 类查的是"结构"：引用的文件在不在、计数对不对、待办登记没登记。
它们查不出真正危险的那种漂移：

> `docs/API.md` 说检测器默认是 `fusion`，而代码默认是 `color`。

这种漂移每条单独看都"文档写得很清楚"，读者照着写就会用错，
而症状是"结果看着还行但不对"—— 与本项目最贵的教训（`s²`）同型：
**弱证据撑了强结论，而合成场景完整盖住了它**。

所以这一节的重点不在"检查器现在绿"，而在**四种漂移都能让它变红，
且点名正确的对象**。只断言"当前跑过"等于空转。

## 落地第一天就抓到的两处真漂移

1. `detector` 成员表：文档 7 个，代码 9 个（少了 `metal`、`generic`）
2. `CameraConfig.ball_diameter_m`：文档 `0.04`，代码 `None`
   （那个值**有意**不给默认数 —— 写死的数会让单目深度按 1:1 比例错掉）

两条都已改正。**不是**检查器挑刺：文档读者会照着 `0.04` 去估深度。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

CHECKER = ROOT / "apps" / "tools" / "check_doc_claims.py"
API = ROOT / "docs" / "API.md"
AGENTS = ROOT / "AGENTS.md"

ok_all = True
checks: list[tuple[str, bool]] = []


def ck(label: str, ok: bool, detail: str = "") -> None:
    global ok_all
    checks.append((label, ok))
    ok_all = ok_all and ok
    print(f"  [{'通过' if ok else '不达标'}] {label}"
          + (f"（{detail}）" if detail else ""))


def run_checker() -> tuple[int, str]:
    r = subprocess.run([sys.executable, str(CHECKER)], cwd=str(ROOT),
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=180)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


# ----------------------------------------------------------------------
print("----- 1. 检查器存在、可跑、当前通过 -----")
ck("check_doc_claims.py 存在", CHECKER.is_file())
ck("已接入 check_standards（E 类）",
   "check_doc_claims" in (ROOT / "apps" / "tools" / "check_standards.py")
   .read_text(encoding="utf-8"))
ck("check_standards 汇总里说了「六类」",
   "六类检查全部通过" in (ROOT / "apps" / "tools" / "check_standards.py")
   .read_text(encoding="utf-8"))

rc, out = run_checker()
ck("当前通过（未改动时）", rc == 0, f"rc={rc}")
ck("三个子项都被报道（不是静默跳过）",
   "插件表" in out and "配置默认值" in out and "判据清单" in out)

# ----------------------------------------------------------------------
print("\n----- 2. 反向自证：四种漂移都必须变红且点名 -----")
base = API.read_text(encoding="utf-8")


def mutate_and_run(old: str, new: str, label: str,
                   must_mention: tuple[str, ...]) -> None:
    """改一处 → 跑 → 必须 rc=1 且输出里出现应点的名字 → 还原。

    还原放在 finally，且**断言逐字相同** —— 判据自己不许把仓库改坏。
    """
    assert old in base, f"变异锚点不在了（{label}）——判据需要更新"
    try:
        API.write_text(base.replace(old, new, 1), encoding="utf-8")
        code, output = run_checker()
    finally:
        API.write_text(base, encoding="utf-8")
        assert API.read_text(encoding="utf-8") == base, "还原失败！"
    ck(f"{label} → 变红", code == 1, f"rc={code}")
    for token in must_mention:
        ck(f"{label} → 点名 `{token}`", token in output)


mutate_and_run(
    "| `detector`     | color / specular / metal / hough / motion / fusion / yolo / yolo_sam / generic | `color`     |",
    "| `detector`     | color / specular / hough / motion / fusion | `color`     |",
    "插件成员漂移",
    ("detector", "metal"),
)
mutate_and_run(
    "| `predictor`    | kalman / quadratic                                           | `quadratic` |",
    "| `predictor`    | kalman / quadratic                                           | `kalman`    |",
    "插件默认值漂移",
    ("predictor",),
)
mutate_and_run("`gate_chi2=9.21`", "`gate_chi2=12.5`", "配置默认值漂移",
               ("gate_chi2",))
mutate_and_run("`init_hits=2`", "`init_hits=2`、`no_such_field=7`",
               "文档写了不存在的字段", ("no_such_field",))

# ----------------------------------------------------------------------
print("\n----- 3. 判据清单双向查 -----")
agents_text = AGENTS.read_text(encoding="utf-8")
tests_on_disk = {p.name for p in (ROOT / "tests").iterdir()
                 if p.is_file() and p.name.startswith("selftest_")
                 and p.suffix in (".py", ".js")}
for name in sorted(tests_on_disk):
    ck(f"`tests/{name}` 在 AGENTS.md §7 有登记", name in agents_text)

# ----------------------------------------------------------------------
print("\n----- 4. 还原后必须重新变绿 -----")
rc, out = run_checker()
ck("还原后通过", rc == 0, f"rc={rc}")
ck("API.md 与快照逐字相同", API.read_text(encoding="utf-8") == base)

print(f"\n共 {len(checks)} 项，不达标 {len(checks) - sum(1 for _, o in checks if o)} 项")
print(f"判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
