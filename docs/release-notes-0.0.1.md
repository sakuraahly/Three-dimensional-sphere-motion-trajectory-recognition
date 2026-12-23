# SphereMotion 0.0.1

本次按项目新的对外版本编号发布 Windows 安装包。`0.0.1` 是明确指定的版本重置；此前 GitHub 上的 `v0.3.3` 以及本地 `0.3.5` 构建仍是历史版本，版本数字大小不表示功能回退。

## 安装包

- 文件：`SphereMotion-0.0.1-setup.exe`
- 大小：97,116,075 字节
- SHA-256：`1497b11ccfc8c1a590b9a14777485baa9f93f10c334e59ea768277710a47e09b`
- 运行方式：Windows 用户级安装；安装包自带 Python 3.14.10、OpenCV 5.0.0 和 Tk 图形界面，不提供自选解释器步骤。

## 本次构建与验证

- 从当前源码重新生成纯净包并用 Inno Setup 6 编译安装器，编译退出码 0；安装器文件属性的 ProductVersion 为 `0.0.1`。
- `installer/verify_payload.py`：通过；337 个源码文件与关键安装文件齐全。
- `installer/build_runtime.py --check`：通过；377 MB 运行时的 manifest 与 staging 均有效。
- 使用 staging 中的 Python 运行 `installer/verify_runtime.py`：通过；Tk 9.0.4、OpenCV 5.0.0、Windows 相机后端与 Rust 原生核可加载。
- `tests/selftest_installer_runtime.py`、`apps/tools/i18n_guard.py --check`、`apps/tools/check_standards.py`：通过。

## 已知限制

- 上一轮源码快照的 fast 回归共 44 项，35 项通过、9 项失败。失败涉及 GUI、Electron、权限等判据；本次版本与打包调整没有修复这些问题。本包不声称全量回归通过。
- 尚未在干净虚拟机完成安装、升级、卸载验证，也未对工业相机进行现场采集验收。上面的运行时自检是 staging 环境验证，不能代替目标机器验收。
- 若当前机器已安装较高版本，`0.0.1` 在数字上是较低版本；安装前请备份不可再生的 `data/` 会话。
