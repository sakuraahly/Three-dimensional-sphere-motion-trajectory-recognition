# SphereMotion 0.3.5

## 本版重点

本版以**本地文档与版本号收口**为主（对应 `docs/planbooks/2026-12-08_下一步与未来行动方案及CC++架构论证.md`
批次 1），不含真机硬件验收。

- **版本号统一为 0.3.5**：`pyproject.toml`、`electron/package.json`、
  `installer/sphere_motion.iss`（`AppVer`）与 `docs/用户手册.md` 适用版本一致。
- **发布说明补齐**：新增本文件；此前发布说明止于 0.3.4。
- **测试数量口径统一**：`docs/用户手册.md` 的回归测试数量与
  `tests/selftest_doc_facts.py` 的 `REAL_TEST_COUNT = 47` 一致
  （46 个 `selftest_*.py` + 1 个 `selftest_electron_gentl_render.js`）。

## 已验证项

以下命令在本版均已实际执行，退出码为 0：

- `python apps/tools/check_standards.py` → RC 0
- `python tests/selftest_installer_runtime.py` → RC 0
- Electron `npm run smoke` → RC 0
- `python apps/tools/sync_facts.py --check` → RC 0

## 2026-12-09 重建：发行版相机与卸载/重装修复

- 生产 Python 运行时固定到 `%LOCALAPPDATA%\SphereMotion\runtime`（系统盘），
  应用本体仍可安装到任意盘；隔离验收用 `/RUNTIMEINAPP`。
- 升级/重装不再把当前 `{app}\runtime` 放进 `[InstallDelete]`，避免先删正在使用的 Python。
- 新增 `installer/verify_runtime.py`：打包前与安装后都检查核心依赖、OpenCV 版本、
  Windows 相机后端（MSMF/DSHOW）与 Rust v5 DLL；失败会中止安装。
- 安装任务新增「重置相机绑定缓存」（默认不勾），只删相机身份/索引缓存，不动标定/会话。
- 卸载页补齐 models，显示实际运行时路径，并写 `%TEMP%\SphereMotion-uninstall.log`。
- 构建脚本改用 Python 标准库解压 zip，不再依赖机器上的 tar 实现。

### 产物

- 文件：`outputs/releases/SphereMotion-0.3.5-setup.exe`
- 大小：`96,048,032` 字节
- SHA-256：`f67970d00c0a0f2a5eed1ebae13b5d2be2224780ad42e3e093e26a1e164371e7`

### 已验证

- `installer/verify_payload.py`：通过（312 个源码文件，运行时/相机后端自检通过）。
- `installer/build_runtime.py --check`：通过。
- `tests/selftest_installer_runtime.py`：全部通过。
- `apps/tools/check_standards.py`：六类全部通过。
- Inno Setup 编译：成功（95.547 s）。

### 本机未执行

按用户要求，**没有在本机执行安装、卸载、重装或真实相机测试**。
干净安装、相机预览、卸载、重装与覆盖升级必须在 VMware 虚拟机里验收后，
才能把本包标记为“已验证可分发”。

## 安装

**发布策略**：0.3.5 出包时，安装包默认自带 Python 运行时，安装过程不提供解释器选择。
当前产物已生成；干净机器与 VMware 验收仍待完成，未完成前不能断言“安装后直接可用”。

## 已知限制（未完成 / 未验证）

- **VMware 干净安装/卸载/重装未验收**：本机按用户要求未执行安装测试。
- **CI 未验证**：本版未声称任何 CI 流水线通过。
- **工业相机未做真机验证**：GenTL / Hikrobot 的现场全流程、720×300 @ 526 fps、
  硬件触发同步、双路同时取帧均**未实测**（B-233 / B-234 仍 `open`）。
- **USB 拔插恢复未回归**：`#0` 拔出再插回同一 USB 口后的角色重解析未验证（B-247 `open`）。
- **Electron 仍为实验原型**：不进安装包 / 纯净包，正式业务交互以 Tk 界面为准。

## 产物

- `SphereMotion-0.3.5-setup.exe` 由 `installer\build_installer.bat` 生成，产物不入库。
  当前构建的 SHA-256 与大小见上；VMware 验收完成前不得对外发布。
