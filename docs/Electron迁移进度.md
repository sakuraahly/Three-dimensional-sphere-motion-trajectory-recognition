# Electron 迁移进度（Track C，2026-12-07 更新至 Sprint 10）

## 架构与边界

Electron 渲染层 → `preload.js` 的受限 IPC（白名单 `daemonCall` / 预览通道）→ `main.js` 的 `DaemonClient` → Python `apps/daemon/server.py` → `apps/_actions.py` 和 `apps/_task_registry.py` → `sphere_tracker/`、`calib/`、`stereo/` 算法库。RPC 契约在 `apps/bridge/daemon_v1.py::RPC_METHODS`，自描述清单在 `apps/bridge/describe.py`（`spec()` / `GET /schema`）。相机连续预览仍由 Electron 主进程启动 `apps/tools/preview_host.py` 并用 `preview_wire.js` 转发帧（一行一个 JSON，帧为 base64 JPEG），尚未搬到 daemon media WebSocket。守护进程不可用时，各视图统一优雅回落到旧的 `app_command.py` 动作桥与 `query_app_state.py` 只读桥，不弹窗、不丢状态。

状态说明：**Sprint 1–10 已交付**表示 RPC 已注册、视图已挂载且 Electron 入口可用；S4-A 起相机页等可见页由模块化视图独占渲染，legacy 代码只做委托。Sprint 10 起真机硬件 E2E 已打通单帧抓帧与隔离态 Device90 / DataManager / Action 合成审计；长时录制、实时跟踪等完整生产流程仍待接入设备现场验收。**待后续阶段**表示缺少等价交互或硬件验证。

## Sprint 8 基线：daemon_v1 共 62 个 RPC

契约唯一来源是 `apps/bridge/daemon_v1.py::RPC_METHODS`，当前登记 **62 个**方法；服务端分发在 `apps/daemon/server.py::RPC_HANDLERS`。分组清单如下（括号内为数量）：

- **Device90 固定步距采集（8）**：`device90.session.create`、`device90.session.load`、`device90.session.status`、`device90.session.capture`、`device90.session.retake`、`device90.session.advance`、`device90.session.finish_segment`、`device90.session.switch_b`，覆盖 schema 2 逐张采集全流程。
- **Mono（9）**：`mono.capture.start`、`mono.calib.load`、`mono.record.start`、`mono.video.analyze`、`mono.realtime.start`、`mono.focal_estimate.start`、`mono.color_calib.start`、`mono.sessions.list`、`mono.error_budget`。
- **Stereo（6）**：`stereo.start`、`stereo.validate`、`stereo.check_setup`、`stereo.verify_calib`、`stereo.realtime.start`、`stereo.sessions.list`，覆盖双目全流程。
- **标定 Calib（2）**：`calib.mono.start`、`calib.device90.start`（中轴 90° 离线标定）。
- **装置档案 Profile（5）**：`profile.list`、`profile.get_active`、`profile.set_active`、`profile.upsert`、`profile.delete`。
- **任务账本 Task（4）**：`task.list`、`task.log`、`task.stop`、`task.events`（S5-B 增量事件流），读取共享账本 `logs/tasks/_registry.jsonl`。
- **相机 Camera（3）**：`camera.list`、`camera.pin`、`camera.probe`（真开相机体检的跟踪任务）。
- **系统 System（4）**：`system.state`、`system.status`、`system.ping`、`system.native_info`（Rust 几何内核探测）。
- **FOV 视场管理（3，S5-A）**：`fov.get`、`fov.set`、`fov.reset`，唯一数据源是 `stereo.profiles` 装置档案与 `apps/_fov_store`。
- **共享 UI 偏好（2，S5.5-A）**：`prefs.get`、`prefs.set`，与 Tk 共用 `config/gui_state.json`。
- **数据管理 Data（8，S3-A）**：`data.sessions.list`、`data.session.inspect`、`data.session.rename`、`data.session.export`、`data.session.trash`、`data.session.restore`、`data.calibs.list`、`data.calib.activate`。
- **会话 / 查看器 / 帮助 / 国际化 / 媒体（8）**：`session.list`、`viewer.trajectory`、`help.topics`、`i18n.catalog`，以及媒体组 `media.echo_test`、`media.preview.status`、`media.preview.stop_all`、`media.snapshot`（S7 新增后三项，配套只读端点 `GET /media/status`）。

合计：8 + 9 + 6 + 2 + 5 + 4 + 3 + 4 + 3 + 2 + 8 + 8 = **62**。

`electron/src/views/` 下已有 **9 个**视图模块：`mono_view.js`、`stereo_view.js`、`calibration_d90_view.js`、`data_manager_view.js`、`cameras_view.js`、`console_view.js`、`help_view.js`、`profiles_view.js`、`viewer3d_view.js`。所有视图统一挂载到 `window.Views.<name>`，公开契约 `{ init, load, render, activate, deactivate }`（help 为 `{ init, render, load }`，cameras 另加 `runProbe`），只写 class 与 `[hidden]`，遵守 CSP `style-src 'self'`，无内联样式、无 `innerHTML` 拼接。

## Sprint 1 → 5.5 迭代记录

1. **Sprint 1（含 S1-B）**：搭通 daemon 契约骨架与总览 / 顶栏 / 设置；`help_view.js`（S1-B）双栏操作指南落地；相机枚举、角色绑定（`camera.list` / `camera.pin`）与 `preview_host` 预览接线；mono / stereo / profiles / viewer3d 视图首次挂载。
2. **Sprint 2**：单目全工具链迁齐——采集、录制、实时跟踪、离线视频分析、单点焦距估计、颜色标定；任务控制台接通 `task.list` / `task.log` / `task.stop`，同时覆盖子进程任务与进程内动作任务。
3. **Sprint 3（S3-A / S3-C）**：`data.*` 8 个 RPC 与 `data_manager_view.js` 落地（S3-A）；`device90.session.*` 8 个 RPC 与固定步距 A/B 向导上线；S3-C 完成页面连线与统一导航，相机模块化视图先挂载到隐藏容器协同刷新。
4. **Sprint 4（S4-A）**：`cameras_view.js` 成为**可见**相机页的唯一渲染者（挂载点即 `.stage[data-stage="cameras"]`），`index.html` 移除隐藏副本，legacy `renderCameras()` 只做委托；9 个视图全部具备端到端可见生命周期，离开页面即 `deactivate()` 释放相机与定时器。
5. **Sprint 5（S5-A / S5-B）**：S5-A 交付 `fov.get/set/reset` 与 `profiles_view.js` 的 FOV 管理、标定同步界面；S5-B 交付 `task.events` 账本增量（stamp 快路径 + changed/dropped diff）与日志增量 tail。同期 viewer3d 补齐预设视角、倍速、Space 快捷键与 CSV 导出，帮助词条支持检索与一键复制，数据管理补齐回收站 / 恢复 / 校准档案切换。
6. **Sprint 5.5（S5.5-A）**：`prefs.get/set` 上线，与 Tk 的 `GuiPrefs` 共用 `config/gui_state.json`（白名单前缀 `mono.` / `stereo.` / `board.`），跨界面记住棋盘尺寸、门限与容器默认值；顶栏新增完整性级别识别（普通 / 管理员 / 低完整性 Low-IL 及低完整性文件标签告警）；`run.bat electron`、`electron-skip-uac`、`electron-elevated` 三个入口固化。
7. **Sprint 7（S7-B 收尾）**：① `task.log` 为 `kind=action` 进程内动作合成结构化审计追踪（返回 `synthetic: true`，含任务键、来源、宿主 PID、状态/退出码、起止时间、耗时与 Meta）；② 相机采图 / 录制 / 体检前自动调用 `_release_previews()` 媒体预览仲裁释放占用机位；③ 单目 `#mono-diag-card` 与双目 `#stereo-diag-card` 标定质量诊断卡上线，展示 `0.6 m` 深度不确定度等指标，用户「强制采用」时保留原始告警可溯源；④ 任务台新增账本 CSV 一键导出（按当前筛选导出 `tasks_ledger.csv`）。同期新增 `media.preview.status` / `media.preview.stop_all` / `media.snapshot` 三个 RPC 与 `GET /media/status` 端点，契约由 59 升至 **62**。

## 模块迁移表（全量，最终状态）

| 模块 / 功能 | Tk 原生入口 | Python Daemon / Bridge 接口 | Electron 视图 | 当前状态 |
| --- | --- | --- | --- | --- |
| 门厅、模式、语言、运行状态 | `_gui_app.App` / `HubWindow` | `system.status`、`system.state`、`system.ping`、`system.native_info`、旧 `query_app_state` | 总览、顶栏、设置 | Sprint 1 已交付 |
| 相机枚举和角色绑定 | `cameras_dialog.CamerasDialog` | `camera.list`、`camera.pin` | `cameras_view.js`（S4-A 起独占可见页） | Sprint 4 已切换；真机待验收 |
| 相机画面与截图 | `cameras_dialog._PreviewPane` | `preview_host.py` / `preview_wire`，daemon media 尚未接通 | 相机页和实时页 | Sprint 1 已交付 |
| 相机真机体检 | `cameras_dialog.CamerasDialog` | `camera.probe` → `cameras.py doctor` 跟踪任务 | `cameras_view.js` 体检抽屉、`runProbe` 委托 | Sprint 4 已交付；真机待验收 |
| 单目误差预算、内参 | `_gui_mono.MonoWindow` | `mono.error_budget`、`calib.mono.start`、`mono.calib.load` | `mono_view.js` 全参数区 | Sprint 1 已交付 |
| 单目采集、检测、跟踪、录制、分析 | `_gui_mono.MonoWindow` | `mono.capture.start`、`mono.realtime.start`、`mono.record.start`、`mono.video.analyze`、`mono.focal_estimate.start`、`mono.color_calib.start` | `mono_view.js` 参数 + 录制 + 分析工具区 | Sprint 2 已交付；真机待验收 |
| 单目全参数与工具（广角 8 参、固定主点、高速档、曝光、球径/距离输入） | `_gui_mono.MonoWindow` | 同上，参数在 daemonCall 前本地校验 | `mono_view.js` | Sprint 5.5 已交付 |
| 双目装置检查与复检 | `_gui_stereo.StereoWindow` | `stereo.check_setup`、`stereo.verify_calib`、`stereo.validate` | `stereo_view.js`、标定页 | Sprint 1 已交付 |
| 双目标定板采集 | `_gui_stereo.StereoWindow` | `stereo.start(capture)` → `_actions.capture_chain_frames` | `stereo_view.js` | Sprint 1 已交付；真机待验收 |
| 四种标定方式（joint / chain / chain_dual / device90） | `_gui_stereo.StereoWindow` | `stereo.start(calibrate)` → `_actions.calibrate_args` / `calibrate_axial_args` | `stereo_view.js` 方法感知表单 | Sprint 5.5 已交付；真机待验收 |
| 标定失败与强制采用 | `_gui_stereo.StereoWindow` | `force_save` 旁路保存，默认走旁路不覆盖正式标定；诊断卡保留原始告警 | `stereo_view.js` 强制采用开关 + 安全确认、`#mono/stereo-diag-card` | Sprint 7 已交付 |
| 中轴 90° 固定步距 A/B 采集向导 | `_gui_device90_capture.Device90CaptureDialog` | `device90.session.*`（8 个）逐张控制器，schema 2 不发 Z_A/Z_B | `calibration_d90_view.js` | Sprint 3 已落地；真机待验收 |
| 中轴 90° 离线标定 | `_gui_stereo.StereoWindow` | `calib.device90.start`，支持成对内参与合并 `.npz` | `calibration_d90_view.js` 离线标定区 | Sprint 5 已交付 |
| 双目录制、容器协商与高速档 | `_gui_stereo.StereoWindow` | `stereo.start(record)` → `_actions.record_args`；容器 auto/mp4/mkv/avi 协商 | `stereo_view.js` 容器下拉 + 高速档 | Sprint 5 已交付；真机待验收 |
| 离线三维分析与回放 | `_gui_stereo.StereoWindow` / 会话选择器 | `stereo.start(analyze)`、`viewer.trajectory` | `stereo_view.js`、`viewer3d_view.js` | Sprint 1 已交付，Sprint 5 增强 |
| 3D 查看器：预设视角 / 倍速 / Space / CSV | `view_3d.Viewer3D` | `viewer.trajectory`，CSV 本地生成 | `viewer3d_view.js`（60fps 画布） | Sprint 5 已交付 |
| 装置档案与 FOV 管理、标定同步 | `_gui_stereo.StereoWindow` | `profile.*`（5 个）、`fov.get/set/reset`（S5-A） | `profiles_view.js` FOV 裁剪框 / 共同输出尺寸 / 余量 | Sprint 5 已交付；真机待验收 |
| 数据管理：列表 / 详情 / 改名 / 导出 | `data_manager.DataManager` | `data.sessions.list`、`data.session.inspect`、`data.session.rename`、`data.session.export` | `data_manager_view.js`（S3-A） | Sprint 3 已落地；真机待验收 |
| 数据管理：回收站 / 恢复 / 校准档案切换 | `data_manager.DataManager` | `data.session.trash`、`data.session.restore`、`data.calibs.list`、`data.calib.activate` | `data_manager_view.js` 回收站标签页 | Sprint 5 已交付；真机待验收 |
| 任务运行、历史、取消、日志、审计与导出 | `_gui_console.ConsoleWindow` | `task.list` / `task.stop` / `task.log`（进程内动作 `synthetic: true` 审计）/ `task.events` | `console_view.js` 自动刷新 + 增量日志 + 账本 CSV 一键导出 | Sprint 7 已交付；真机待验收 |
| 帮助和搜索、一键复制 | `help_window.HelpWindow` | `help.topics` 读取 `help_content.SECTIONS` | `help_view.js` 双栏检索、代码胶囊复制 | Sprint 1 起交付，Sprint 5 增强 |
| 跨界面共享 UI 偏好 | `_gui_app.GuiPrefs` | `prefs.get` / `prefs.set`（S5.5-A），落 `config/gui_state.json` | mono / stereo 视图自动存取 | Sprint 5.5 已交付 |

## 共享 UI 偏好：prefs.get / prefs.set

Tk 的 MonoWindow / StereoWindow 通过 `apps._gui_app.GuiPrefs` 把用户改过的输入写进 `config/gui_state.json`。Electron 的 mono / stereo 工作台经 `prefs.get` / `prefs.set` 读写同一个文件、同一批键，用户在任一界面改的棋盘尺寸、门限、容器默认值，另一界面立即认账。服务端只接受白名单前缀 `mono.` / `stereo.` / `board.`（含 `board.cols` / `board.rows` / `board.square_mm`），派生量与路径类键一律拒收，防止该 RPC 变成任意配置写入口。

## Sprint 7 收尾：审计追踪、预览仲裁、诊断卡与账本导出

- **进程内动作的结构化审计追踪**：`kind=action` 动作不产生独立日志文件，`task.log` 检测到这类任务（或无日志文件）时，从共享账本 `_registry.jsonl` 取 start/end 行，合成任务键、标题、模块/来源、宿主 PID、状态/退出码、起止时间、耗时、摘要 Meta 与停止原因，并在响应中标记 `synthetic: true`，支持 offset/max_bytes 增量读取；日志面板不再对进程内动作显示空状态。
- **采图前媒体预览仲裁**：`mono.capture.start`、`mono.record.start`、`device90.session.capture`、`camera.probe`、`stereo.start` 执行前统一调用 `_release_previews(reason)`，释放 daemon 持有的预览机位，避免抢占；仲裁次数、最近释放原因与时间经 `media.preview.status`（及 `GET /media/status`）回报，`media.preview.stop_all` 可一次性释放全部预览槽。
- **标定质量诊断卡**：单目 `#mono-diag-card`、双目 `#stereo-diag-card` 只读展示标定质量与不确定度，含焦距/直径/系统偏差分量与 `0.6 m 深度 σ`；用户「强制采用」未过门槛的标定时，卡片显示「用户强制采用（已保留原始告警）」并保留原始判定与告警清单，强制保存的不可用标定另有标记，保证告警可溯源。
- **任务账本 CSV 一键导出**：任务台按当前状态 tab + 关键词筛选，一键导出 `tasks_ledger.csv`（列：key、title、kind、source、status、exit_code、pid、started_at、duration_s），UTF-8 BOM + CRLF，经 `<a download>` 本地下载，不依赖额外主进程通道。
- **媒体契约扩展**：新增 `media.preview.status`、`media.preview.stop_all`、`media.snapshot`（单帧 base64 JPEG 或结构化不可用错误）三个 RPC 与只读端点 `GET /media/status`，daemon_v1 方法总数由 59 升至 **62**。

## Sprint 10 实测交付（真机 + 自动化，2026-12-07）

- **外壳配置原子持久化**：新增 `shell:readPrefs` / `shell:writePrefs` IPC，偏好写入 Electron 自己的 `outputs/electron_userdata/shell_prefs.json`，**不碰工作区 `config/`**。只认 `theme` / `preset` / `sidebarCollapsed` / `enabledModules` 四个白名单键，主题与预设按枚举校验、模块按 `UI_MODULES` 过滤；白名单外的键整体拒绝。写盘走同目录临时文件 + `rename`（带进程号与自增序号防并发互踩），要么旧值要么新值；冒烟启动先快照原文件、结束前原子还原，反复跑烟雾不污染用户偏好。
- **总览 4 步快速就绪导航条 + 全局快捷键**：总览页挂载 `.qs-strip`（`#overview-qs-strip`），四张卡片依次为 ① 相机绑定、② 标定质量、③ 录制与数据、④ 三维与帮助，实时显示就绪 / 待办状态（角色绑定、标定是否 present、会话数），点击分别导航到对应视图。全局快捷键 `Ctrl+1..9` 按侧栏顺序（overview / cameras / realtime / capture / calibration / stereo / mono / profiles / viewer3d）跳到第 N 个视图，`Ctrl+/` 打开操作指南并聚焦 `#help-search`；输入框 / 文本域内不抢键，导航条与卡片只写 class、无内联样式，符合 CSP `style-src 'self'`。
- **真机硬件 E2E 闭环**：`electron/verify_hardware_e2e.py` 拉起真实 daemon（`apps/daemon/server.py --watch-stdin`）+ 真实 UVC 相机 + 一次性临时目录。实测相机 `#2` 经 Daemon `media.snapshot` 走 Windows `MSMF` 后端抓帧，得到 **1920×1080 / 178,010 字节 JPEG**，请求结束即在 `finally` 中即时释放相机句柄；`%TEMP%` 隔离态下 Device90 固定步距 A/B 会话、DataManager 会话改名 / 导出 / 回收站 / 恢复 / 校准档案、Action 合成审计追踪共 **8/8 项全过**，临时目录清理完成、daemon 退出码 0。
- **全链路自动化 E2E 冒烟**：最新一次 `runSmoke` 实测总项数 **115 项（110+）全部 `true`、0 失败**，其中含 11 项 `S10-A` 专项（偏好 roundtrip / 拒绝未知键 / 还原、四步就绪条渲染与导航、`Ctrl+/` 等）；全程「无内联样式（CSP style-src self）」「无 CSP 违规或未捕获错误」两项均为真，零 CSP / 控制台报错。

## 启动入口与 Low-IL 兼容

- `run.bat electron`：自提权启动，续跑校验 High/System 完整性级别；`run.bat electron-skip-uac` 是提权取消或仅看界面时的逃生门；`run.bat electron-elevated` 用于显式提权路径。门厅「Electron 工作台（实验）」按钮统一走该入口，仅仓库带 `electron/` 时出现。
- 主进程显式传 `--no-sandbox`，启动 `SphereMotion.exe`（electron.exe 硬链接），任务栏图标与 Tk 主界面一致。
- 顶栏识别当前完整性级别并读取文件标签：普通权限、管理员、**低完整性（Low-IL）**；当程序文件带低完整性标签或继承低完整性标签时明确告警，管理员重启目标带低完整性标签时在提交 UAC 前提示限制，不静默失败。

## 验收缺口

- 62 个 RPC 已完成契约登记与处理函数分发。Sprint 10 真机硬件 E2E 已在真实 daemon + 真实 UVC 下验证单帧 `media.snapshot`（MSMF 1920×1080）与 `%TEMP%` 隔离态 Device90 / DataManager / Action 合成审计 8/8；但长时录制容器协商、实时跟踪、完整标定质量等端到端生产流程仍需接入设备现场验收，这是客观硬件边界，不随契约登记或单帧 E2E 而消除。
- 相机连续预览数据路径仍是主进程到 `preview_host.py`，没有整体迁移到 daemon WebSocket media：daemon 已提供单帧 `media.snapshot`、预览仲裁与 `media.preview.*`，但连续取帧窗口仍走 preview_host。
- 数据管理写操作（导出、回收站、恢复、标定激活）已迁移到 `data.*`，Sprint 10 E2E 在 `%TEMP%` 隔离根下验证了改名 / 导出 / 回收站 / 恢复全链路；但在真实工作区数据根上的落盘、回收站与备份行为仍待现场确认。
- 语言 / 模式切换在 Electron 内仍只改内存不写回配置；`electron/` 为实验原型，不进安装包 / 纯净包，正式业务交互仍以 Tk 界面为准。
