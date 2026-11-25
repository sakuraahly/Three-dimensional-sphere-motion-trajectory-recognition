# SphereMotion 0.3.4

## 本版重点

- **Hikrobot USB3 Vision（Harvester/GenTL）可选后端**：按 serial 寻址，不进
  OpenCV 的 `#N` 编号空间；MVS + Harvesters 是外部可选依赖，见
  `requirements-mvs.txt`，不打包进安装包。
- **高速双目预设**：`--high-speed` = 100 µs 曝光 + 720×300 居中 ROI + 请求
  526 fps；本机双路实测各约 522 fps。改变 ROI 后必须用同一档重新标定。
  当前入口是命令行，GUI 尚无高速档开关。
- **卸载勾选页 + 自动停进程**：程序文件必删；data / config / logs / outputs /
  runtime 勾上才删，默认保留。卸载前用 `installer/stop_app.ps1` 只按安装目录
  与内嵌运行时匹配本程序进程，不按 `python.exe` 名字乱杀。
- **任务管理器进程名**：安装包生成 `SphereMotion.exe` 专用副本，launcher 与
  `run.bat guiw` 优先用它，找不到才退回 `pythonw.exe`。
- **相机角色被清空时不再打开不存在的相机**：`run.bat` 只在配置里同时有
  left/right 时才用角色名，否则回落 `--auto-cameras`。
- **修复双目模式窗可同时打开**：切换装置档案后，另一套几何窗口会立即关闭。
- **新装首次启动自动建档案**：自动创建并选中「平行装置」，引导先完成标定。
- **安装完成页快速开始可打开**：用 `notepad.exe` 打开 README，不依赖 `.md`
  文件关联。
- **覆盖升级**：沿用上次安装目录，只删代码目录，保留
  `config/ data/ logs/ outputs/ models/`。
- `launcher.exe` 保持管理员权限启动，且不显示终端窗口。

## 安装

运行 `SphereMotion-0.3.4-setup.exe`，按向导选择 Python（推荐自带运行时）。

## 产物

- `SphereMotion-0.3.4-setup.exe`（由 `installer\build_installer.bat` 生成，产物不入库）
  - SHA-256 / 大小：出包后在本文件补真实值；未填前不得对外发布。
