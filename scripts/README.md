# `scripts/` — 研发门禁与发布工程脚本

> 架构归属（`AGENTS.md §7.5`）：本目录存放**仅面向研发与发布**的工程脚本，与面向用户的业务应用（`apps/`）和核心算法库（`sphere_tracker/`、`calib/`、`stereo/`）明确分层；**不随用户安装包分发**。

## 目录结构

| 路径 | 职责 | 常用命令 |
| --- | --- | --- |
| `scripts/dev/gate.py` | 一键研发门禁（`standards` + `i18n-guard` + `tests/runner.py unit/fast`） | `python scripts/dev/gate.py`（或 `--fast`） |
| `scripts/dev/check_standards.py` | 六类规范落差自查 | `python scripts/dev/check_standards.py` |
| `scripts/dev/i18n_guard.py` | 界面中文未纳入多语言门禁 | `python scripts/dev/i18n_guard.py` |
| `scripts/dev/sync_facts.py` | 派生事实计数校验与同步 | `python scripts/dev/sync_facts.py --check` |
| `scripts/release/make_clean_bundle.py` | 纯净发布包构建与白名单校验 | `python scripts/release/make_clean_bundle.py --check` |

> 阶段 3 过渡说明：上述脚本目前转发至 `apps/tools/` 原实现以保证 `run.bat` 与既有 47 项契约零破坏；后续待全仓引用切完后再将实现主体迁入并移除旧路径。
