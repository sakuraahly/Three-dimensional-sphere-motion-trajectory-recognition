# AGENTS.md — 球形物体三维运动轨迹识别 · 项目宪法

> **任何 agent / 协作者进入本目录，先读这一份。**
> 它是本项目的**唯一权威**：目录、命名、放置、依赖方向、提交、质量底线都只在这里定义。
> 其他文档只提供**细节**；与本文冲突时**以本文为准，并顺手把冲突的那份改掉**。
>
> **基于 STC 生成（2026-10-10）。**
> STC 的当前分支**不带检查器**，所以落差检测由本项目自己做：
> `run.bat standards` → `apps/tools/check_standards.py`（引用 / 来源 / 计数 三类）。
> 经过与原因见 `docs/交接文档.md` §12。

---

## 0. 继承的全局原则（不重复，只列要点）

来自用户级 `AGENTS.md`，本项目全部适用：

- **约束先行**：没有规范的工作空间不动手；要改规范，**先改文档、再改实践**。
- **第一性原理**：从"要解决什么"出发，不因"惯例如此"照搬。
- **不要谄媚**：方案有问题直接说；发现更好的做法直接提，不等问。
- **交互体验优先**：优先级高于技术偏好与代码整洁度。用户不需要说明书。
- **改完必验**：test / lint / build，不要只改不验。
- **不注释掉报错来让代码跑起来**，找根因。
- **密钥不进代码。**
- **`git push` 等指令**，不自动执行。
- **工作流**：规划 → 计划文档 → 自我审查 → 确认有备份 → 执行 → 自测 → 写文档 → 提交 → 汇报。
  任何拿不准的节点都可以征询用户。
- **过程 / 职能 / 确定性（全局 §九–§十二，硬约束）**：
  ① 结论要有**产物**（命令+输出+退出码 / 路径 / commit），没产物 = 未验证；
  ② Bug 追到**最末端根因**（表象→直接原因→机制原因→根因，每层带证据），
     到不了就写明证据缺口 —— **"测试变绿"≠"根因解决"**（本项目已被 `s²` 教训过）；
  ③ **职能先定死再动手**（越界三信号：让用户在多个文件间挑、把该推断的转嫁用户手填、反向依赖）；
  ④ **能脚本的不要问模型**；必须用模型时写明原因、边界、兜底。
  落地清单见 `STC\standards\05-过程与确定性.md`。

---

## 1. 这是什么

用**两台普通 USB 摄像头**，实时识别球形物体的三维位置、重建轨迹并预测。
单目侧（`src/sphere_tracker/`）负责"看见球"，双目侧（`src/calib/` + `src/stereo/`）负责"定位球"。

**深度靠视差**，这是双目存在的全部意义；单目只能靠球径先验，精度差一个量级。

---

## 2. 怎么跑（唯一入口）

```powershell
cd D:\MY_CODING_PROGRAM\Three-dimensional-sphere-motion-trajectory-recognition
run.bat                  :: 双击即可：找 Python → 查依赖 → 自动装 → 启动界面
```

| 参数 | 直接做 |
| ---- | ------ |
| （不带） | 图形界面（默认） |
| `cli` | 命令行界面 |
| `setup` | 相机设置（左 / 右 / **无关**） |
| `check` | 相机检查（编号漂移） |
| `precheck` | 标定前置检查 |
| `calibrate` | 双目标定 |
| `verify` | 标定复检 |
| `run` | 实时检测 |
| `diag` | 相机画质 / 链路诊断 |
| — | `python apps/tools/cameras.py doctor` —— **真开相机**体检"能不能跑双目"（只报告，不改配置） |
| — | `python apps/tools/cameras.py modes` —— **逐档真开**报实际分辨率/实测帧率（只报告，不写 config 与 `camera_modes.json`） |
| — | `python apps/tools/cameras.py autobind` —— serial 锚点 + 排除法 + 画面指纹，自动绑定 left/right（成功才写 config） |
| `electron` | 启动 **实验性 Electron 界面原型**（`electron/`；不依赖 Python 探测；不替换 Tk 主线） |
| `test [full]` | 回归测试（默认 fast 档；`test full` 跑全套） |
| — | `run.bat elevation-plan <mode>` —— **只回答**"这个模式会不会申请提权"（`ELEVATE=yes|no`），不提权、不探测、不启动；判据靠它验决策而不弹 UAC |
| — | `run.bat env` —— **只回答**"当前会用哪个 Python"（`PY=`/`SOURCE=`/`VERSION=`/`OPENCV=`），探测的唯一产地，`launcher.exe` 也读它 |
| `standards` | 规范落差自查（引用 / 来源 / 计数 / 待办 / **文档事实** / **根目录** 六类） |
| `i18n-guard` | 中文未纳入多语言系统检查：AST 扫界面写入点，未进词典/新表就报文件:行号（`--strict` 还查"已登记但没调翻译"）。**另查「标签工厂」**（2026-12-01，B-187）：`Surface.param_*` / `readonly_row` 的显示文字是**位置参数**，不进 `i18n_extract.TEXT_POSITIONAL` 就永远进不了资源，而 `i18n_extract --check` 照样说"一致" —— 按**方法名模式**守，以后加 `param_slider` 也会红 |
| `gate` | **提交前的自动门**：`standards` + `i18n-guard` + `test fast -j auto`（约 45 秒）。`.githooks/pre-push` 调它；**不 pause**，可被非交互调用 |

**启动模式（2026-11-26）**：GUI 每次启动都先弹「开发者模式 / 用户模式」二选一
（`apps/_gui_run_mode.py`，上次选择只作预选）。配置 `config/run_mode.txt` 不入库，
缺/坏配置回落用户模式；自动化用 `SM_RUN_MODE=developer|user` 跳过弹窗。

**双模式策略（2026-11-27）**：差异的**唯一产地**是 `apps/run_policy.py`，
界面层只调 `run_policy.active()`，不许各写一份 `if mode == ...`。矩阵：

| 维度 | 用户模式 | 开发者模式 |
| --- | --- | --- |
| 启动自检 | 不跑 | **子进程**跑 `i18n_guard` + `check_standards` + 版本采集，汇总成 `[DEV] 开发者自检报告`（中文原文 + 英文词典） |
| 异常提示 | 只显示既有友好句（已登记词条） | 追加异常类型 / 文件:行号，并可展开完整堆栈 |
| 任务失败提示 | 只说"没跑成功 + 多半是参数不对"，不漏命令与日志路径 | 追加命令 / 退出码 / 完整输出路径（`TaskRunner` 的 `detail_hook` 由 app 层注入，底层不认识模式） |
| 诊断日志 | 不写 | `logs/misc/<时间片>/dev-session_*.log`（路径唯一来源 `sphere_tracker.paths.log_dir`） |
| 功能入口 | 门厅工具条原样 | 多一个 `开发诊断`（guard / standards / 打开日志目录） |
| 身份标识 | 无 | 门厅品牌栏 `[DEV]` 徽标 |

**GUI 宿主里不许闪控制台黑框（2026-11-28）**：`apps/tools/check_standards.py`
内部的 `git` / 子 Python 若不带 `CREATE_NO_WINDOW`，Windows 会为每个子进程新建
控制台窗口、命令结束即关，用户看到的就是"进入开发者模式一直闪黑框"。该文件的
4 处 `subprocess.run` 统一走 `_no_console()`；`apps/_task_runner._spawn()`
按位或上 `CREATE_NO_WINDOW` 且保留 `CREATE_NEW_PROCESS_GROUP`（CTRL_BREAK
整组中断仍有效）；开发者自检 spawn `query_app_state.py` 也必须带
`CREATE_NO_WINDOW`。判据在 `selftest_ci_gate.py`④，实测 `conhost.exe` 计数
修复前 +1 / 修复后 +0。

**开发者自检必须在子进程里跑（2026-11-28 用户报"打不开 / 卡住"）**：`check_standards`
是纯 Python 的 AST / 文件扫描，**当时**本机要 87 秒（其中 83 秒是 140 次逐条
`git check-ignore` 子进程，每次 0.58 s），期间几乎一直占着 GIL；放在 GUI 线程里
（连后台线程也一样）会让 Tk 主循环拿不到时间片，Windows 直接标记
"python.exe 停止与 Windows 交互"。现在两件事都做了：
① `run_policy.Policy.startup_report()` spawn
`python -B apps/tools/query_app_state.py diagnostics`（180 s 超时、隐藏控制台）
再解析 JSON；② `check_standards` 的忽略判定改成一次 `git check-ignore --stdin -z -v`
批量查询（**注意否定规则 `!` 也会被打印，必须排除**），87 s → **5.6 s**。
实测事件循环最大间隔 0.06 s（修复前 >180 s 不响应）、自检总耗时 6.5 s。
`开发诊断` 窗里的「运行规范自查」同样走子进程 + `after()` 回主线程。

**开发者专属文案也是中文原文 + i18n（2026-11-28 用户报"只支持英文"）**：
上一轮为避开并发改词典，把 `[DEV] Startup report` / `DEV diagnostics` 全写成
ASCII，中文用户看到的是一屏英文技术标签。现在 `apps/run_policy.py` 已进
`i18n_extract.SCAN_NAMES`，报告与诊断窗的标签都走 `i18n.t()/tf()`：
中文模式显示中文、英文模式显示整句英文。`[DEV]` 徽标仍是纯 ASCII（身份标记，
不是自然语言）。`run_policy.active()` 未被 `run()` 显式配置时一律回落用户模式，
防止回归测试直接建 `App()` 时冒出开发按钮污染判据。方案见
`docs/planbooks/2026-11-27_双模式运行策略.md`。

**界面主线程不许做长 IO，后台线程不许碰 Tk（2026-11-28 用户报"点按钮卡死"）**：
两类根因都归这一条。①**清理类按钮**（垃圾清理的 `clean_junk`、回收站的
`move_to_trash` / `restore_batch` / `purge_batch`）原来在 Tk 主线程同步删文件、
搬目录 —— 删几十个会话缓存要十几秒，窗口整片变白、标题栏出现"未响应"；
现在统一走 `apps/_bg.Background`：后台线程执行，结果进 `queue`，
主线程 `after(60)` 轮询交付，`busy` 单飞防重入。②**开发者诊断与启动自检**
原来在后台线程里直接调 `widget.after()` 回投 —— tkinter 不是线程安全的，
两个 worker 同时回投会争 `_tkinter` 的内部锁，偶发整窗无响应；现在同样走
`Background`，后台线程一行 Tk 都不碰。
判定标准：**主线程单次阻塞 ≤ 150 ms**。判据：`selftest_ci_gate.py` 静态断言
（不许写回"主线程同步删除"与 `dlg.after(0)`），`selftest_gui_budget.py` 动态判据
（把删除打桩成 1.2 秒，实测主线程最大间隔 0.05 秒）。方案见
`docs/planbooks/2026-11-28_按钮卡死与主线程阻塞.md`。

**图标必须逐窗口设，`default=` 不算设上（2026-11-28 用户报"图标还是羽毛"）**：
Tk 在 Windows 上 `wm iconbitmap ... -default` 只登记"默认图标"，当前窗口的
`WM_GETICON` 仍是 0（任务栏显示 Tk 内置羽毛），而且**不会被 Toplevel 继承**。
`apps/app_identity.apply_all()` 的做法：根窗 + 现有 Toplevel 各设一次
`iconbitmap(ico)`，再用 `bind_class("Toplevel", "<Map>")` 兜住之后新建的窗口
（本项目 10+ 个 Toplevel，靠人记必漏）。测量时必须用
`FindWindowW(None, 标题)` 拿**顶层** HWND —— `winfo_id()` 是 Tk 内部子窗口，
对它发 `WM_GETICON` 永远是 0，会误判成"没设上"。

**任务栏图标的取值顺序：窗口图标 ≠ 任务栏图标（2026-11-26 第三次报障，前两轮修错了层）**：

任务栏按这个顺序取值，**前面的命中就不看后面的**：

1. 若进程设了 `AppUserModelID`，找**开始菜单里 AUMID 匹配的快捷方式**，用那个 .lnk 的图标；
2. 找不到 → 回退到**进程 exe 的图标**（`GetClassLongPtr` / exe 资源）；
3. 最后才是窗口的 `WM_GETICON`。

前两轮修的都是第 3 条：`WM_GETICON` 非 0，把句柄里的像素抠出来也确实是
`RGB(130,139,245)` 的靛蓝球 —— **但任务栏照旧是羽毛**，因为第 1 条命中了
（`set_windows_app_id()` 设了 AUMID）却找不到匹配快捷方式，于是落到第 2 条，
而 GUI 由 `pythonw.exe` 跑（本机 `config/python_env.txt` 的 `kind=adopted`，
外部 conda），`pythonw.exe` 里嵌的就是 Python 羽毛。

**所以"图标改好了"的判据必须是 `SHGetFileInfo(exe)` 的中心像素**，不是
`WM_GETICON` 非 0。修法：`run.bat` 的 GUI 分支把 `pythonw.exe` 复制成
`SphereMotion.exe`，再用 `apps/tools/make_app_exe.py` 把 `app.ico` 写进它的
PE 资源（`BeginUpdateResource` + `RT_GROUP_ICON`）。现在任务栏 / Alt-Tab /
任务管理器三处同时正确，顺带解决了"进程名是 pythonw.exe"。

两个坑必须记住：
- **「已是最新」不能按 mtime/大小判断**：复制出来的 exe 与源 pythonw 同大小同
  mtime，用那两个判据会让补丁**永不执行**（第一次实测就是这样：跳过成功、图标还是羽毛）。
  判据要比图标内容的字节。
- **Python 3.14 下不许从 `EnumResourceNamesW` 的回调里进 Python**：
  `Fatal Python error: _PyThreadState_Attach: non-NULL old thread state`，
  进程级 abort，try/except 兜不住。改成盲写资源 id。

判据：`tests/selftest_taskbar_icon.py`（含"pythonw.exe 的图标**不是**我们的"
这条反向自证，证明判据不空转）。

**Electron 启动必须由外部传 `--no-sandbox`（2026-11-28 用户报"打不开工作台"）**：
本机实测不带它时 Chromium 在**执行 main.js 之前**就退出 —— 进程几秒后消失，
`outputs/electron_main.log` 连文件都不会创建。所以
`app.commandLine.appendSwitch` 兜不住，`Popen` / `run.bat` 都必须显式传。
正常启动现在也写 `outputs/electron_main.log`（`--smoke` 另写
`electron_smoke.log`），并记录 `did-fail-load` / `render-process-gone` /
`child-process-gone` / `ready-to-show` 5 秒超时兜底。

**权限：按入口检查实际令牌（2026-12-03 更新）**：

| 入口 | 提权？ | 为什么 |
| --- | --- | --- |
| `launcher.exe` | ✅ 强制 | `launcher.manifest` 的 `requireAdministrator`；`icon.rc` 的 `1 24` 把它编进 PE（光有 .manifest 文件不算） |
| 直接双击 `run.bat` / Tk 主线 | 按模式 | 启动关口按模式判断，见 `run.bat elevation-plan` |
| **`run.bat electron`** | ✅ | 低于 High 时请求 UAC，续跑仍须验证 High/System |
| **Tk 门厅的「Electron 工作台」** | ✅ | 统一走 `run.bat electron` |
| **Electron 顶栏「管理员重启」** | 由用户发起 | Windows 接受且启动器检查通过后，旧实例退出并释放单实例锁 |

- `electron.exe` / `SphereMotion.exe` 的清单是 `asInvoker`，**继承调用者的令牌** ——
  所以"从哪个入口进"决定是不是管理员。不要给它们单独加 `requireAdministrator`
  （那会让 `--version`、`--smoke` 这类自动化也弹 UAC）。
- **判据只能用完整性级别**：`whoami /groups` 里的 `S-1-16-12288` = High（管理员）、
  `S-1-16-8192` = Medium（普通）。`net session` / `fltmc` 在本机普通权限下
  `cmd /c` 包装下也返回 0（实测），拿它们判断会把"未提权"认成"已提权"→ **静默不开相机**。
- 「必须管理员才能开相机」这条**不是硬前提**：本轮非提权 shell 打开 aoni left
  成功出帧（MSMF 1920×1080 / 1.1 s）。提权留着当保险，但别拿它当"打不开就是这个原因"
  的结论 —— 见 `docs/安装包制作与交接.md` §1。
- 判据：`tests/selftest_ci_gate.py::_elevation_checks()`（清单内容 + 真的编进 exe +
  run.bat 的提权分支 + 幂等标记 + 逃生门 + 门厅不绕过）。
- Electron 总览分别读取主进程与 Python 诊断子进程的令牌。摄像头出帧与标定有效性各有实际判据。
  管理员重启使用一次性 Windows 事件传回启动前检查结果，用户取消或回执超时保留窗口。
  已确定的重启目标若带有低完整性标签，Electron 在提交 UAC 前报告这一限制。
  文件标签与进程令牌分别读取。取不到标签时仍按原入口处理。
  流程与验收见 `docs/planbooks/2026-12-03_Electron布局与运行条件.md`。

**交付包不含 `docs/`：规范自查返回 2（跳过），不是 1（不通过）**：
`docs/待办清单.md` 是开发期台账，`make_clean_bundle` 的公开文档白名单不含它。
`check_standards.main()` 在 `docs/交接文档.md` 缺失时打印说明并返回 **2**；
`query_app_state.diagnostics` 带 `skipped`，`run_policy` 摘要显示"规范自查：跳过"。
**源码仓库里缺它仍然报错** —— 三态是为了区分"没有文档"与"文档不一致"，
不是给真丢失开后门。「开发诊断」窗的「打开待办清单」会打开它，
文件不在时说明"只随源码仓库分发、在仓库根目录 docs/ 下"。

**任务管理器必须自己刷新，且跨进程任务要留历史（2026-11-28 用户报"很多新任务没注册"）**：
`ConsoleWindow` 以前只在打开时 `refresh()` 一次 —— 之后别的窗口起的任务永远
不出现、跑完还停在"运行中"。现在每 1.2 s 自动刷（`TICK_MS`，只刷任务表，
不碰用户正在读的日志区）。跨进程任务靠 `_task_registry.external_history()`
进主表：数据管理导出、Electron 的录制/标定/重建跑完仍留一行，
`iid` 用 `ext:<key>`；选中外部行时 `_selected_tid()` 必须返回 `None`
（它没有本进程 tid），「中断」走 `TaskRunner.kill_pid_tree(pid)`。
**账本时钟只有一个**：`started`/`ended` 都是 wall clock；
`register_end` 的 `started` 继承 start 行，`ended` 用 `time.time()` ——
`Task.ended` 是 `monotonic()`，混进来会让耗时算出负数。
`source == "runner"` 的记录不进历史（本进程已有 `Task` 行，否则同一任务两行）。

**Electron 实验界面（2026-11-27 用户裁决，2026-11-28 扩为可执行）**：`electron/`
是独立前端，用侧边栏 / 顶栏 / 状态栏验证新观感；`run.bat electron` 直接起，
**不走 Python 探测**。它已通过 `app_command.py` 接上相机枚举/绑定、离线标定、
双目/单目录制与三维重建，但**实时预览仍留在 Tk 主线**（需要连续取帧窗口）。
模式与语言切换仍只改内存；唯一写盘是 `config/electron_ui.json`（启动器的样式
与功能组合，`config/**` 已忽略）。Tk 主线（`apps/gui_main.py`）与 36 个回归
测试均不受影响；本原型不进安装包 / 纯净包。旧结论「不换 Electron」只对
**迁移主界面**继续有效，见 `docs/界面技术选型论证.md`。

**Electron 真数据桥（2026-11-28）**：`electron/src/main.js` 按需 spawn
`apps/tools/query_app_state.py` 的五个**只读**子命令（`sessions` /
`sessions-light` / `status` / `tasks` / `diagnostics`），stdout JSON 经 preload
白名单进渲染层；无常驻端口、
不写 `config/`、不启动硬件。解释器取自 `config/python_env.txt` 的 `python=` 行。
**spawn 必须带 `windowsHide: true`**（等价 `CREATE_NO_WINDOW`），否则重演黑框。
`diagnostics` 跑完整 `check_standards`，批量化后本机实测 ~6 s（此前 84 s），
因此后台加载、首屏只等三个快查询；DEV 面板在结果回来前显示 `checking…`。
方案与验收见 `docs/planbooks/2026-11-28_Electron后端桥接与界面升级.md`。

**Electron 动作桥与启动器（2026-11-28 第二轮）**：`app_command.py` 只认四个动作
（`record-stereo` / `record-mono` / `calibrate-stereo` / `reconstruct`），每个都先
`preflight`；预检不通过只返回结论、**绝不 spawn**。`start` 把 spec 交给
`_task_host.py` 后立刻返回 key，日志落在 `logs/tasks/<日期>/electron-*.log`，
`logs/tasks/_registry.jsonl` 与 Python 主线共用一份；`stop` 按注册表 PID
`taskkill /T /F` 整棵树。录制 argv 仍由 `apps/_actions.py` 生成，桥里只摘掉
Tk 用的 `--preview/--wait-key`；离线标定是唯一例外（`_actions` 没有 dir 分支），
只补 `--left-dir/--right-dir/--no-show` 三个词。启动器每次启动都出现：
四种样式预设（主题 + 强调色 + 密度）与八个功能模块开关，写
`config/electron_ui.json`；自动化（`--smoke`）跳过启动器且**不写**这份配置。
方案见 `docs/planbooks/2026-11-28_Electron真机流程与启动器.md`。

**Electron 的应用身份（2026-11-28 第三轮：用户报图标/进程名没改、打不开）**：

- **进程名**：Windows 用 exe 文件名当进程名。`run.bat electron` 在
  `node_modules/electron/dist/` 里用 `mklink /H` 造一个 `SphereMotion.exe`
  硬链接（不占额外空间、Electron 升级自动跟随；FAT/exFAT 才退回复制），
  然后**直接起这个 exe**，不再经 `npm start`（npm 不在 PATH 时旧写法静默无窗口）。
- **任务栏图标 / 标题**：`BrowserWindow({ icon: assets/icons/app.ico,
  title: 球形物体三维运动轨迹识别 })` + `app.setName('SphereMotion')` +
  `app.setAppUserModelId('SphereMotion.Main')`；`package.json` 补 `productName`。
  `index.html` 的 `<title>` 也是项目中文名（frameless 窗口的任务栏文字取它）。
- **Tk 主线同源**：`apps/app_identity.py` 给根窗 `iconbitmap/iconphoto` 并设同一
  个 AppUserModelID；图标母版由 `apps/tools/make_app_icon.py` 生成
  （`assets/icons/app.ico` 七档、`app.png`），`--check` 只校验。
- **入口**：门厅工具条在仓库里存在 `electron/src/main.js` 时多一个
  「Electron 工作台（实验）」按钮（`_open_electron`，清掉宿主注入的
  `ELECTRON_RUN_AS_NODE` / `NODE_OPTIONS` 后 Popen）；安装包 / 纯净包不带
  `electron/`，按钮不出现，不会变成死入口。
- **打不开时必须有话说**：单实例锁拿不到时不再 `app.quit()` 静默退出，
  弹原生对话框说明"已有实例、已尝试切前台、看不到就结束 SphereMotion.exe"。
- 判据：`selftest_ci_gate._app_identity_checks()`（图标存在且合法、main.js 真的
  传 icon / AUMID、run.bat 用 SphereMotion.exe、单实例有提示、Tk 也套用身份）。

**图标必须跟着分发走（2026-11-28 第四轮：用户报"TK 界面的图标没有改"）**：
根因不是 `iconbitmap` 写错，而是**纯净包白名单漏了 `assets/icons/`**——
装完的目录里根本没有 `app.ico`，`iconbitmap` 静默失败 → 退回 Tk 的羽毛。
两条腿一起修：

- `make_clean_bundle.EXTRA_GLOBS` 加 `assets/icons/*.ico` / `*.png`
  （`ALLOWED_SUFFIX` 本来就有 `.ico`，漏的是收集白名单）；
- `app_identity.icon_paths()` 在资源缺失时**现场生成**：调用
  `make_app_icon.build_into(日志目录/icons, sizes=(16,32,48,64))`，实测 0.27 s、
  只算一次。老包 / 裁剪包也不会退化成羽毛；
- 安装器 `[Icons]` 显式 `IconFilename: {app}\assets\icons\app.ico`，桌面/开始菜单
  不再依赖 launcher.exe 里嵌的旧图；`make_app_icon.build()` 同时刷新
  `native/launcher/icon.ico`（原生启动器与安装器共用同一张母版）。
- 判据：`selftest_ci_gate._identity_and_preview_discovery_checks()`（纯净包含图标、
  缺资源时能现场生成、相机管理有空状态）。

**Electron 相机实时预览（2026-11-28 第四轮：用户报"完全没有可以执行的功能"）**：
`apps/tools/preview_host.py` 是独立进程，一行一个 JSON（`ready` / `frame` /
`error` / `end`），帧是 base64 JPEG；主进程 `preview:start|stop|snapshot` 转发给
渲染层，渲染层只换 `<img src>`。每个 slot 一个进程（相机页一个、实时页左/右/主
各一个），互不影响；**关窗 / 退出 / 切页都会停**，父进程关掉 stdin 时宿主自己
`os._exit`，不会留下占着相机的孤儿。

> ⚠️ **2026-11-26 本轮实测推翻了下面那条旧结论** —— 先看这条再看旧的：
>
> 同一台机器、同两台 aoni 相机都插着，用 node（等价 Electron 主进程）spawn
> `preview_host.py`：
>
> ```
> node spawn --index 2 → READY 2 960x540，722 行输出，EXIT 0
> node spawn --index 0 → exit=3，"无法打开摄像头 0，已尝试全部后端与分辨率"
> Python spawn --index 2 → 同样 READY 960x540，359 行
> ```
>
> 也就是说 **node 父进程 spawn 出来的子进程能正常出帧**，"Chromium 进程树被
> 安全软件限制"**不成立**。之前那一轮把 `--index 0` 打不开误判成了进程树限制 ——
> 实际原因是**索引语义错配**：`device.order`（PnP 位次）被当成 OpenCV 采集索引
> 传下去，而 `order=0` 在 DSHOW 里根本不是那台相机（本机 `order 0` = aoni left，
> 但 DSHOW 下打不开；`order 2` = 内置相机，能开）。
>
> 教训与 §9 那条同型：**弱证据（打不开）撑了一个强结论（系统限制）**，而且
> 一撑就是一轮。现在这条记录本身成了"别再据此放弃预览"的护栏。

> ⚠️ 旧记录（2026-11-28，**结论已被上面推翻**，保留作历史）：
> 同一个 `preview_host.py` 直接用命令行跑能出帧（内置相机 800×450 / ~12 fps），
> 但当时观察到"由 Electron 主进程 spawn 出来的子进程一个后端都打不开"，
> 于是判定为 Chromium 进程树的设备访问限制。

方案见 `docs/planbooks/2026-11-28_图标与Electron启动修复.md`。

**Python 必须用绝对路径**：`%USERPROFILE%\miniforge3\envs\myenv\python.exe`。
裸 `python` 会解析到 msys64 那个没装 opencv 的解释器 —— 但 `run.bat` 已经
用"真跑一次 `import cv2`"的方式绕开了这个坑，所以**优先用 .bat，不要手敲 python**。

---

## 3. 目录结构与放置规则（唯一权威）

```
run.bat / install.bat / uninstall.bat         ← 根目录：运行 / 安装 / 卸载入口（全英文）
apps/gui_main.py / apps/cli_main.py          ← 入口壳：`apps/gui_main.py` 只做两件事 —— 默认启动新 GUI + 拒绝 `--legacy`（经典界面已废止并封存，2026-12-04；旧 `Launcher` 存档于 `legacy/gui_main_classic.py`，任何入口都不 import）/ CLI 主程序（已搬出根目录）
launcher.exe                                ← 编译产物（不是脚本），双击静默起 GUI
native/launcher/  Go 源码（main.go 启动编排 + splash_windows.go 原生 Win32 双缓冲启动动画窗）+ 图标 + build.bat ← 重建 launcher.exe 的唯一来源
src/sphere_tracker/   单目核心库（检测 → 跟踪 → 预测）；discovery.py = 会话目录枚举（全仓库唯一口径，纯 stdlib，不拉 cv2/scipy）；video_files.py = 原始左右录像文件名唯一产地；api/ = **新内核契约面**（结构化结果，与现有实现并存）
src/calib/            双目标定（离线一次）
src/stereo/           双目逐帧（同步 → 成对取帧 → 配对 → 三角测量）
apps/             可执行程序；tools/ 放一次性设置与诊断；bridge/ = **新桥标准**（信封 + 自描述）
electron/         实验性 Electron 界面原型（主进程 / 安全桥 / 渲染层；不接业务、不进发布包）
tests/            回归测试（48 个，改动后必跑）
docs/             文档
assets/ data/ config/ outputs/ models/ legacy/   静态素材 / 录制数据 / 运行期产物 / 旧实现存档（`legacy/gui_main_classic.py` = 已封存的经典 Launcher，只存档、不可 import）
logs/             运行日志（按来源 + 时间分片；路径唯一来源 paths.log_dir()）
```

### 七条放置规则

1. **库代码放 `src/sphere_tracker/`、`src/calib/`、`src/stereo/`**，不写进 `apps/`。
   判据：能被 import 复用 = 库；跑一次就有结果 = app。
2. **测试放 `tests/`，一次性工具放 `apps/tools/`**。改动代码后 48 个回归测试必须能一键复跑。
3. **能重新生成的东西不进版本库**（`outputs/`、`config/`、权重、视频素材）。
4. **交付物不放 `outputs/`**。`outputs/` 的语义是"删了也能重新生成"，
   而开题报告、答辩稿删了就没了 —— 它们放 `docs/` 或课程目录。
5. **根目录只放运行 / 安装 / 卸载这三个入口脚本，且一律英文文件名**。
   2026-11-05 放宽了旧规则（旧版写"只放那三个启动脚本、不要加第四个"）：
   安装器与卸载器是**分发版**必需的用户入口，塞进 `apps/` 反而没人找得到。
   现在的清单是 `run.bat`（主入口 + 所有单步参数）、`install.bat`、
   `uninstall.bat`；两个 `.py` 主程序已搬进 `apps/`，根目录不再有 `.py`。
   **除此以外不要在根目录加脚本**；要"只做某一步"给 `run.bat` 加参数。
   `launcher.exe` 是**编译产物**、不是脚本：把 `.bat` 包成无黑框的双击入口
   （找 Python / 转参数都不另写一份逻辑），源码在 `native/launcher/`，
   产物不入库、换机器用 `build.bat` 重建。
   同日全部入口改英文名，文档里的文件名引用已同步；旧名与对应关系见
   git 历史（`git log --follow -- apps/gui_main.py`），历史叙述中的旧名
   不作为当前路径使用。
6. **不可再生的录制数据放 `data/`**，不要放 `outputs/`（语义是"删了能再生"），
   也不要放 `assets/`（那是入库的静态素材）。`data/` 默认不入库，
   **必须单独备份**；一次采集 = 一个目录 + `session.json`。
7. **日志写 `logs/<来源>/<时间片>/`，不写 `outputs/`**（2026-11-04）。
   来源 = `tasks` / `calib` / `capture` / `realtime` / `misc`，路径只能来自
   `sphere_tracker.paths.log_dir()`。新入口加日志时，在 `apps/_common.LOG_TAGS`
   登记 tag → 来源；漏了会落到 `misc`（不丢，但下次排障得先猜）。
   与 `outputs/` 的区别是**为什么把它放在根目录**：`outputs/` 整个删了都能重跑，
   日志却是出问题后唯一能回看的东西 —— 所以它平级放在根目录、单独清理，
   不跟着 `outputs/` 一起被当成一次性产物。

### 数据管理：会话枚举与分组**各只有一份产地**（2026-11-09）

数据管理面板从"按时间平铺"改成"文件资源管理器式的分组目录"之后，下面两条是硬约束。
它们不是风格偏好 —— 两条都已经被违反过一次，代价是**会话在界面上静默消失**。

**① 会话枚举只有一份实现**：`sphere_tracker.discovery.discover_session_dirs()`
（递归、命中即剪枝、深度上限 5、纯 stdlib）。数据管理、会话列表、标定入口、
`view_3d` 默认打开**全部**走它。三个入口只是它的不同包装，谁都不许再写第二份：

| 入口 | 身份 |
| ---- | ---- |
| `sphere_tracker.discovery.discover_session_dirs` | **唯一实现** |
| `stereo.sessions.list_sessions` | 直接调它（`recursive=True, strict=True`）；以前是 `glob("*/session.json")`，只扫一层、漏 15 段 |
| `apps/_stereo_layout.candidate_session_dirs` | **多根包装**（`strict=True` + resolve 跨根去重）。多根场景可以用，但别再把它当独立扫描器 —— 它已经没有自己的扫描逻辑了 |
| `apps/_session_index` | 只转发导入（分组树 / `index.json` 仍在这里） |

- **不许自己写 `iterdir()` / `rglob()` 拼一份，也不许自己写
  `looks_like_session` 过滤** —— "漏一个判据就看不见一段会话"正是这样来的。
  要哪一档判据就传参数：**宽**（`strict=False`，默认）= `session.json` **或**
  视频 / `derived` / `calib`（半成品也要列出来给人修，数据管理用这档）；
  **严**（`strict=True`）= 只认 `session.json`（会话列表 / 标定 / 校验用这档）。
- **`recursive=False` 不是"旧口径"了**：它是**同一个循环**把深度上限压到 2
  （根记第 0 层，正好覆盖「根 → 分区 → 会话」），**同样做过滤**。
  旧的"不过滤、连 `实验1` 这种空目录都返回"的实现已删除。
  想"只看两层"就传这个参数，别回去写 `glob` —— 那正是三套扫描器的起点。
- **去重不许按目录名**：`parallel/20261021-120000` 与 `angled/20261021-120000`
  是**两段不同会话**，按 `d.name` 去重会吃掉一段（`apps/_gui_stereo.py` 里
  那行 `if d.name in seen` 已删）。要按 `resolve()` 后的路径。
- **它为什么在 `src/sphere_tracker/` 而不是 `src/stereo/`**：放 `apps/` 不行
  （`src/stereo/` 不许 import `apps/`）；放 `src/stereo/` 方向对但**代价错** ——
  `stereo/__init__.py` 会把 `pair_source`（cv2）与 `sync`（scipy）拉起来，
  `import apps.data_manager` 从 **0.06s 变成 1.56s**（数据管理窗口多等 1.5 秒）。
  搬到最底层后 **0.29s**。纯 stdlib 的目录枚举不该背重依赖的账，而这个代价
  **在代码里完全看不出来**，只能靠计时发现。

**② 分组定义只有一个产地。** `apps/_session_index.group_of()`。
树节点、`index.json` 的 `group` 字段、导出包的目录名**全部调它**。
逻辑是"虚拟集合（`data/collections.json`）优先，没有就按磁盘相对目录兜底"。
任何地方再写一次"父目录名就是分组"，两处迟早对不上 ——
用户在面板里归的类和磁盘上的位置本来就是可以不一致的两件事。
（注意两个产地要分清：**枚举**在 `src/sphere_tracker/discovery.py`，
**分组**在 `apps/_session_index.py`。）

> 为什么这两条要写进 AGENTS.md 而不是只写在模块文档串里：
> 枚举口径漏扫是**静默**的（同一份磁盘 44 / 29 两个数，没有任何提示），
> 分组口径分叉也是静默的（树上在「梨子」、表里写着「实验1」）。
> 静默失效只能靠"不许有第二份实现"来防，加测试只能测已经想到的那几种用法。
>
> 判据：`tests/selftest_session_index.py` 钉四入口集合相等、宽严子集关系、
> `recursive=False` 是真子集（含变异自证）；`tests/selftest_doc_facts.py` 守着本节的引用与计数。
> 口径的完整说明在 `src/sphere_tracker/discovery.py` 的模块文档串
> （"为什么分组是虚拟的"那半在 `apps/_session_index.py`）。

### 标定图：一次采集 = 一个会话子目录（2026-11-09）

`outputs/chain_frames/` 与 `outputs/mono_calib_frames/` 的**根层不放图片**，
只放 `_current.json`（当前会话指针）和若干 `<时间戳>/` 会话目录：

```
outputs/chain_frames/
  _current.json                  ← 当前会话指针（schema: calib-session-pointer/1）
  20261109-195500/
    session.json                 ← 装置档案 / 棋盘 / 采集档 / 创建时间
    left/  board_b/  pair/  ref_pair_left/  ref_pair_right/  ...
```

- 每次点「采集标定板图…」/「拍单目标定图」由 `apps/_actions.py` 的
  `new_chain_session()` / `new_mono_session()` 新建一次会话；四段图、自检、
  标定**全部**读 `_current.json` 指向的那一个目录
  （`current_chain_dirs()` / `current_mono_dir()`）。采集/自检/标定是不同子进程，
  靠持久化指针共享会话，不靠窗口里的临时变量。
- **没有当前会话就明确报错，绝不回落读根层图片。** 以前固定目录追加，真机实测
  `board_b` 344 张里混了 11-04 的 304 张与 11-08 的 40 张（相机/分辨率还不同），
  `mono_calib_frames` 60 张混了两天；相机一移动，旧图就是负面资产。
- 旧图已按用户指示送 **Windows 回收站**（2026-11-09，可恢复；清单与不碰范围见
  `outputs/calib_cleanup_20261109.md`）。
- 判据：`tests/selftest_plugins.py` §17，含「退回固定目录就红」的反向自证。
- CLI 手动跑 `calibrate_stereo.py --method chain` 仍要显式给 `--left-dir` 等；
  `calibrate_mono.py` 的默认 `--dir` 指向根层（现在是空的），会明确报「没有图像」，
  不会把历史图混进去。GUI 是唯一自动建会话的入口。

### `apps/tools/` 里其实是十二组东西

| 组 | 文件 | 用途 |
| -- | ---- | ---- |
| **相机 / 标定**（12） | `cameras.py` `list_cameras.py` `camera_quality.py` `capture_board.py` `check_stereo_setup.py` `check_chain_inputs.py` `measure_fov.py` `make_calibration_board.py` `calibrate_color.py` `calibrate_focal.py` `export_calibration.py` `set_world_frame.py` | 课题主线（含"按空格存棋盘图"的采集工具，供链式/单板标定用；"**chain 输入自检**：拍完先跑，5 秒查出姿态覆盖不足、参考段板动了、双板同框图检不出两块板"；"**量两路固有视场差**：从一段双目录像取一帧存进装置档案，之后平行标定直接复用，不必每次重估"；以及"拍一张地面棋盘图定世界系"） |
| **文档与事实**（6） | `sync_facts.py` `check_standards.py` `check_doc_claims.py` `check_silent_failure.py` `check_test_count.py` `build_sbom.py` | 校验派生事实（计数 / 清单）、规范落差（引用 / 来源 / 计数 / 待办 / **文档事实**）、静默失效（没出口的字段 / 吞异常 / 阈值散落）、生成 / 更新 SBOM。`check_doc_claims` = **B-25 的落地**：把 `docs/API.md` 里**本来就要维护的表格**（插件成员/默认、配置默认值）与 `AGENTS.md §7` 的判据清单当成可执行事实，真跑 `plugins.names/default` 与 `dataclass()` 逐项比对 —— 散文没法验，表格可以 |
| **内参合并**（1） | `merge_mono_intrinsics.py` | **左右两次单目标定 → 一份中轴 90° 模式能吃的双目内参**（2026-12-02 用户报"中轴模式跑通很困难/不知道怎么指定内参"）。缺口很具体：单目产物只有 `K/D` 一份，而 `calibrate_device90` 的 `--intrinsics` 要 `StereoRig` 基线名、**必须同时含 K1/D1/K2/D2**，两者之间原本没有任何工具连接。产物写 `.npz`（矩阵，`StereoRig.load` 只从这读）+ `.json`（元数据），并标 `intrinsics_only: true` / `extrinsics_source: placeholder` —— R/T 是占位，**不许**当普通标定结果喂给三维重建 |
| **数据 / 会话**（4） | `check_dataset.py` `migrate_data_layout.py` `estimate_radius.py` `export_motion.py` | 校验录制会话（视频 / 标定 / 同步）；把旧布局 `data/sessions/*` 搬到 `data/stereo/*`（可 `--dry-run`，同名绝不覆盖，幂等可重跑）；**从图上复核 seed 半径**：把 `estimate_radius_px()` 的估计与 `seeds.json` 原值并排打印（`--overlay` 出圈图），两者不一致时不替人改，只标出来；**轨迹 → 运动量导出**：位置 / 速度 / 加速度逐点落盘（缺值写空串、按段切开、窗口按秒给），口径与已知局限写进 `motion_meta.json`，供下游做卡尔曼 / S-G 滤波（`docs/运动数据交付说明.md`） |
| **性能 / 剖析**（1） | `profile_stages.py` | 分段计时（读帧 / 检测 / 跟踪 / 配对 / 三角测量）：给"优化哪里"提供数据，**先量再决定** |
| **单目 / 对比**（1） | `mono_vs_stereo.py` | 单目按球径先验估深 vs 双目三角测量，逐帧比 Z / X / Y；球径未知时反推等效直径 `D_eff = 2rZ/f` 并看它稳不稳（**不瞎填一个 40 mm 然后下结论**） |
| **球检测器**（2） | `export_ball_dataset.py` `train_ball_detector.py` | 把"点选 + 跟踪"的结果自举成 YOLO 数据集（**按会话切分**，正/负样本都收），再微调 `yolo11n` 并用**圆心误差**（不是 mAP）验收；训完 `models/ball_yolo.pt` 会被 `YoloDetector` 自动优选 |
| **界面走查**（1） | `gui_walkthrough.py` | 按真实用户流程走一遍新 GUI：逐步截图、量裁切、**每点一个按钮都留状态条前后对照 + 任务日志尾 + 退出码 + 产物是否出现**（截图只作证据、不作通过依据）；只走不需要硬件的路径，录制/标定/清理只检查不点击 |
| **Electron 桥接**（4） | `query_app_state.py` `app_command.py` `_task_host.py` `preview_host.py` | `query_app_state`：只读查询桥（`sessions` / `sessions-light` / `status` / `tasks` / `diagnostics`；`sessions-light` 不解析 traj3d.json），复用 `discover_session_dirs` 唯一枚举口径，不写 config、不启动相机。`app_command`：受控动作桥（`cameras` / `pin-camera` / `calib-pairs` / `trajectory` / `preflight` / `start` / `stop` / `tasklog`），录制与重建的 argv 仍来自 `apps/_actions.py`，预检不通过绝不 spawn。`_task_host`：一次性任务宿主，把工作进程的 stdout 写进 `logs/tasks/`、把 start/end 写进注册表，被 Electron 停止时整棵树一起结束。`preview_host`：相机预览宿主，一行一个 JSON（`ready`/`frame`/`error`/`end`），帧是 base64 JPEG；**关 stdin 就 `os._exit`**（孤儿保护）；按 identity 找设备，**采集索引必须实测**（`capture_index`），绝不用 PnP 位次 `order` 去开相机。三者 **必须带 `CREATE_NO_WINDOW`** 启动（2026-11-28 黑框教训） |
| **交付 / 打包**（3） | `make_clean_bundle.py` `make_app_icon.py` `make_app_exe.py` | `make_clean_bundle`：按白名单生成**纯净交付 zip**（只含源码与运行必需物）：打包前反查 `.gitignore` 一致性、禁入目录 / 大二进制 / 个人标识，`--no-tests` `--no-assets` 可再瘦身；不读 git 索引，所以已入库的 docs/ 史料不会被打进去。`make_app_icon`：纯标准库画应用图标（深色圆角底 + 靛蓝球 + 青色轨迹环），一次生成 `assets/icons/app.ico`（7 档 16–256）与 `app.png`；Tk 与 Electron 共用同一份，`--check` 只校验不重画（2026-11-28 用户报任务栏图标仍是 Python 羽毛 / Electron 原子）。`make_app_exe`：把 pythonw.exe 复制成 SphereMotion.exe 并用 `BeginUpdateResource` **把 app.ico 写进 PE 资源**（任务栏优先读 exe 图标，只设窗口图标不够；2026-11-26 第三次报障） |
| **多语言 / 文案**（2） | `i18n_extract.py` `i18n_guard.py` | `i18n_extract`：扫描 GUI 源码里**用户看得见**的中文（不收注释 / docstring / 内部日志），自动登记进双语资源并用 `apps/i18n_seed.py` 的领域词典生成英文；`--check` 给 CI 发现漏登记的新文案，`--write` 生成 `apps/i18n_data.py`（保留人工译文），`--stats` 看覆盖率。新增界面文字不用手改两份文件。**扫描口径**：直接字面量 + `t()`/`tf()`/`append()` 首参 + 显示常量 + **局部元组/列表/字典赋值**（`specs = ((标题, 说明, ...), ...)` 循环解包后传给 `card()` 的那种，2026-11-23 补）；f-string 碎片不收，改走 `tf()` 占位符模板。`i18n_guard`：补 `--check` 的盲区——它只问"词典里有没有"，不保证界面写入点真调了 `i18n.t()`；新工具用 AST 扫 `set_status` / `_events.put` / 控件 `text=` 等写入点，中文没进旧词典或新表就报 `文件:行号 原文` 并退出 1，`--strict` 还提示"已登记但没调翻译"；已接进 `run.bat gate` |
| **界面点按**（1） | `gui_clickthrough.py` | **真实点击**走一遍：启动 GUI → 点「平行双目·进入」→「换相机…」→「预览这台」，每步截图存 `outputs/gui_click/`。用 `pywinauto` 发真实鼠标事件（`conda install -n myenv -c conda-forge pywinauto`）；桌面锁屏（2）、没开窗（4/5）、**目标窗口切不到前台（6）**、**点了但 `camera_preview.log` 没变化（7）**、**点击坐标不在目标窗口上（8）** 一律报"没点过/没证据"并退出，**绝不假装成功**（2026-11-08 抓到过一次"✔ 点完"其实是点在 WorkBuddy 窗口上）。2026-11-09 静态查明 exit 5 的根因是**比例坐标依赖窗口尺寸**：门厅卡片贴顶固定高度，校准截图 996x865 而那次点击落在 y=1615；现在点前用 `WindowFromPoint` 核对坐标归属，并在 exit 5 时打印窗口尺寸诊断。真实鼠标点按仍待实机复验。这是 `AGENTS.md §7.3` 的执行器 |

> **argv 只能有一个产地**：界面（`apps/_gui_*.py`）里**不许出现 `"xxx.py"` 字面量**，
> 一律调 `apps/_actions.py`。理由不是整洁 —— 同一个动作在两套界面各拼一遍 argv，
> 已经连着出过三次"界面说做了、命令行没收到"的静默缺陷（录制少了 `--preview`、
> 球径按 mm 传给按米收的参数、「检查装置」一个参数都不传）。
> 判据：`selftest_gui_budget` 用 AST 扫，出现即红；经典界面（`apps/gui_main.py`，
> **已废止**）是 **棘轮式豁免**（只减不增）。

> 第三组把"文档说的"和"实际是什么"对齐；加工具时**必须在本表登记**
> （`sync_facts.py` 会检查这一条）。

> **为什么不拆成 `apps/tools/ppt/`**：这 8 个文件的路径在 7 份文档里被引用
> **55 处**，搬家要同步改 55 处 —— 拿"目录好看"换"亲手制造一次文档漂移"，
> 性价比是负的。**分组已在此处写明，够用了**；哪天真的碍事再搬。

### `apps/` 顶层：18 个可执行脚本 + 29 个私有模块

`apps/localization/` 是**独立的子包**（Unity 风格的新多语言映射系统，2026-11-24），
不属于上表的顶层模块：稳定 id 的 Key Registry + 每 Locale 一张表 + Smart String
+ 回退链 + 按实际取值记账的缺译审计 + 可逆新旧桥接。
**旧 `apps/i18n.py` 一行未改、仍是默认实现**；新系统默认不接管，
要接管调 `enable_bridge()`（`disable_bridge()` 回退）。桥接开启时同时订阅
`registry.on_change()`（StringChanged）：新入口切语言也会刷新已开窗口，
旧入口切语言仍只刷一次、不重复。详见 `docs/用户手册.md` §12.0。

| 组 | 文件 | 用途 |
| -- | ---- | ---- |
| 主线（4） | `run_stereo_video.py` `run_all.py` `run_realtime.py` `run_video.py` | 离线双目三维重建 / 一条命令编排 3→6 / 实时单目 / 离线单目 |
| 标定与录制（6） | `record_stereo.py` `record_mono.py` `calibrate_stereo.py` `calibrate_mono.py` `verify_stereo.py` `fov_dialog.py` | 双路录制（含 session.json）/ **单目纯录制（只写原图，不叠标注；带 `.json` 元数据，供"先拍后检"）** / 自动标定 / 单目内参标定（棋盘图 → `config/mono_calibration.json`，带质量判定）/ 标定复检 / **FOV 管理器**（两路固有视差：看/量/清，存进装置档案供标定复用） |
| 数据与导出（6） | `data_manager.py` `cleanup_dialog.py` `export_visualization.py` `seed_picker.py` `profile_dialog.py` `junk_dialog.py` | 数据管理面板 / 清理回收站 / 导出标准 JSON / 点选球心 seed / **装置档案管理**（多套装置各配一份标定路径，新建/切换）/ **垃圾管理器**（日志 / 临时产物 / 字节码 / 回收站：按项勾选 + 按时间筛，分"删了下次跑就有"与"删了要重拍"两档） |
| 查看与测试（2） | `view_3d.py` `run_tests.py` | 3D 轨迹查看器 / 回归测试运行器（唯一跑全套的地方） |
| 私有模块（29） | `i18n.py` `i18n_seed.py` `i18n_data.py` `_bg.py` `_common.py` `_window.py` `_workbench.py` `_data_export.py` `_cleanup.py` `_collapsible.py` `_gui_geometry.py` `_task_runner.py` `_gui_widgets.py` `_gui_app.py` `_gui_run_mode.py` `run_policy.py` `app_identity.py` `_stale.py` `_gui_console.py` `_gui_mono.py` `_gui_stereo.py` `_gui_bench.py` `_mono_sessions.py` `_actions.py` `_fov_store.py` `_stereo_layout.py` `_stereo_sessions.py` `_junk.py` `_open_in_explorer.py` | 不是入口，被上面那些 import（**参数块**与日志 / 窗口与按键 / 会话摘要 / 导出逻辑 / 清理逻辑 / 折叠区 / 布局计算 / **任务进程管理与停树** / **界面长活的后台执行薄层（queue 收集 + 主线程 `after` 轮询；2026-11-28 修"点按钮卡死"）** / **新界面控件层** / **App 与门厅** / **启动模式二选一 + 开发者清单（2026-11-26，配置 `config/run_mode.txt`；用户模式不加载 guard）** / **双模式策略唯一产地（2026-11-27：自检 / 异常分层 / 诊断日志 / DEV 入口；`active()` 未配置回落用户模式；2026-11-28 自检改子进程，避免 check_standards 占满 GIL 让窗口假死）** / **应用身份（窗口图标 + Windows AppUserModelID，Tk 与 Electron 共用同一份图标；2026-11-28）** / **「代码在 X 更新过、本窗口跑的还是旧的」检测（2026-12-02：GUI 在 16:32 启动、修复 16:37 写盘、用户 16:43 点按钮 —— 同一问题被报第五次，因为 Python 不重载已 import 的模块且界面一句话不说）** / **控制台** / **单目窗** / **双目窗** / **会话工作台** / **单目会话** / **动作→命令行（argv 的唯一产地）** / **FOV 记录在标定与档案间的搬运** / **双目会话的磁盘布局（按装置分区：找得到、判得出属于哪套装置）** / **会话管理动作（回收站软删 / 改装置模式并搬分区）** / **垃圾白名单与清理（唯一会主动减少磁盘文件的模块：只删扫描出来的路径）** / **在系统文件管理器中打开或定位路径的共用薄层（纯 stdlib、不弹窗；Windows 运行时取 `os.startfile` 以便自动走查打桩不误弹窗口；失败抛 `OpenInExplorerError` 由调用方呈现）**） |

> ⚠️ **这张表的组名刻意不加粗** —— `sync_facts.py` 只在 `apps/tools/` 的清单上
> 做计数，但它解析的是 AGENTS.md 里**所有**形如 `| **名字（N）** |` 的行。
> 这里照着加粗，那 15 个 `apps/` 脚本会被当成"工具分组"，然后因为磁盘上
> `apps/tools/` 里没有它们而报"列了但不存在"。要改格式，先改那个解析器。

---

## 4. 命名规范

| 对象 | 约定 | 例 |
| ---- | ---- | -- |
| 库模块 | 全小写、下划线分词、**名词** | `camera_registry.py` `pair_source.py` |
| 可执行脚本 | 全小写、下划线分词、**动词开头** | `calibrate_stereo.py` `check_stereo_setup.py` |
| 私有辅助模块 | `_` 前缀，**必须只被 import、不能顶层执行** | `_preview_lib.py` `_common.py` |
| 回归测试 | `selftest_<被守护的模块>.py` | `selftest_camera_motion.py` |
| 中文文件名 | 现在**只用于文档**（`docs/*.md`）；脚本 / 程序 / 产物一律英文 | — |
| 代码标识符 | 一律英文 | — |
| 备份文件命名 | 格式、撞车、保留份数、原子写的**唯一实现**在 `apps/_common.py`，见下「第 7 条」 | `<原名>.bak-<YYYYmmdd-HHMMSS>` |

> ⚠️ **`_` 前缀有硬含义**：`_preview_lib.py` 是"import 时才定义函数"的真库；
> 而曾经名为 `_overflow_lib.py` 的那个文件**import 就执行、还读 `sys.argv`**，
> 是个 CLI 脚本 —— 名字与实质相反，连维护者都要先查一遍它是不是死代码。
> 已改名为 `check_overflow.py`（动词开头，符合上表）。
> **加文件前先对一眼这张表。**

### 第 7 条：备份文件命名（2026-11-10 裁决：**只定规范、不动历史**）

全仓库只有一份实现：`apps/_common.py` 的 `atomic_write_with_backup`。四处写入点
（`apps/_session_index.py` 的 `save_collections`、`apps/data_manager.py` 的
`update_session_meta`、`apps/_stereo_sessions.py` 的 `_rewrite_json`、
`apps/_junk.py` 的清理策略）一律调它或引用它的策略常量，**不许再留第二份格式
字符串**；备份查找/清理的 glob 也取自同一处的 `backup_glob`。

- 备份名：`<原名>.bak-<YYYYmmdd-HHMMSS>`；同一秒撞车时从 `-2` 起追加
  `<原名>.bak-<YYYYmmdd-HHMMSS>-<n>`（`n` 从 2 起）。
- 临时文件：`<原名>.tmp-<pid>`，同目录写完后 `os.fsync` 再 `os.replace` 原子替换；
  **绝不在原文件上直接 `json.dump`**。备份内容是原文件的逐字节副本（不重新序列化）。
- 保留份数：**默认最近 5 份**（`DEFAULT_KEEP_BACKUPS`，`save_collections`）；
  `session.json` 的回滚点是**显式策略差异** —— 写时不裁剪，由 `apps/_junk.py` 的
  `KEEP_BAK_PER_SESSION` 在清理阶段保留**最近 3 份**（`SESSION_KEEP_BACKUPS`）。
  两者通过 `keep_backups` 参数 / 策略常量传递，**不抹平**。
- **历史文件保留原名，不批量改名。** `config/` 下 9 个备份名里的
  `-before-identity-fix`、`-broken-both-roles-same` 等携带"备份发生在什么操作之前"
  的信息，改成纯时间戳会把信息抹掉；批量改名/迁移还会动到用户资产。
  本条只约束**新写入**，不追溯既有文件。理由与清单见 `docs/交接文档.md` §103、
  `docs/outputs保留清单.md`。

---

## 5. 依赖方向（单向，禁止反向）

```
plugins                             （最底层：只认 kind → name → 工厂，不 import 本项目任何模块）
    ↑
config / types / geometry          （不依赖任何本项目模块）
    ↑
detectors/  camera_motion/
    ↑
track / predict / sources / viz / camera_registry
    ↑
pipeline                            （编排）
    ↑
calib → stereo                      （双目，依赖库但不被库依赖）
    ↑
apps / tests                        （只调用，不被调用）
```

- **`plugins` 在链条最底**：它只维护"有哪些实现"，不认识任何具体实现，也不 import 上游。
  各模块**自己**在 import 时往它登记（`detectors/registry.py`、`predict.py` 尾部、
  `calib/methods.py` 等），因此依赖方向不变 —— 是"同名登记"而不是"上层反向依赖"。
- **新增一种实现 = 新建一个文件 + 一行 `@plugin(...)`**。**禁止**在任何入口、`choices=`、
  帮助文本、`config.py` 注释里再手写名字清单：那份清单只准有注册表一份
  （`tests/selftest_plugins.py` 用 AST 扫，出现即判红）。
- `camera_registry` 与 `sources` 同层：只**惰性** import 一次 `sources`
  （`camera_registry.py:397`），其余只用标准库；反过来 `sources` 不 import 它，不成环。
- **反向依赖**（如 `geometry.py` 去 import `pipeline`）会立刻把项目变成一团乱麻。
  库层（`src/sphere_tracker/` `src/calib/` `src/stereo/`）**不许** import `apps/` —— 由同一条 AST 测试守着。
- **模块划分已经审计过：分层清晰、无循环依赖 → 不做大改。**
  不要为了"整洁"重排目录；`sources.py` 是下一个拆分候选，但**别为了拆而拆**。

### 5.1 两个契约面：`src/sphere_tracker/api/`（新内核）与 `apps/bridge/`（新桥标准）

> 2026-11-26 用户裁决：「如果有问题（比如强依赖 GUI，而不是 GUI 根据有的模块而建立），
> 这就是要修改的，**但是不要修覆写目前的，而是重构一个新的内核，和一套新的接口标准**」。
> 所以这两个包是**纯新增**，旧实现一行未改，两者并存；谁来用由界面择一决定。

**为什么要新内核（三条已被违反的形态，各自带证据）**

| 形态 | 旧位置 | 后果 |
| --- | --- | --- |
| 吃 `argparse.Namespace` 并**写回** | `stereo/pair_source.py:1411, 1432-1437` | 库层反向依赖 CLI 形状；新界面想用必须先造 Namespace |
| 中文枚举当判定结果 | `calib/stereo_calib.py:891, 1474-1484`；`stereo/record_plan.py:130` 用 `"仅链路测试" in verdict` 做**逻辑** | 机器只能字符串匹配；测试把中文钉成了 ABI；i18n 一旦覆盖 `calib/` 逻辑立刻断 |
| `print` 当输出通道，GUI 正则反解 | `calib/capture.py:325` → `apps/_workbench.py:103`；`apps/_gui_stereo.py:2905` **手工造假 stdout** | 加一个消费方就加一份正则；结构化数据变文本再变回来 |

**新内核的边界（硬规则）**

- 三个入口**全是包装，不重写算法/判定**：`assess_calibration()` 读
  `calib/stereo_calib.py` 的判定；`check_frame()` 调 `calib/board.detect_board()`
  的真实测量；`open_pair()` 调 `stereo/pair_source.from_args()` 只把 print 转事件。
- `src/sphere_tracker/api/` 里**零 `print`、零 `import argparse`、零 `import apps`**，
  由 `tests/selftest_api_kernel.py` 的 AST 判据守着（不是约定，是红灯）。
- 公开名字**只有 `__all__` 一份**（`PUBLIC_NAMES`），并带 `API_VERSION`；
  破坏性改动必须 +1。
- **等价性靠对拍证明，不靠"看起来对"**：`CalibQuality.code` 与旧中文 `grade`
  双向一一对应（映射表互逆 + 真实标定文件逐份对拍）；
  `check_frame.mean_brightness` 与旧 print 文案里解析出的数字差 < 1e-6。
- 反向自证是必须的：改映射表一项 / 写非法 code / 删「不可用」三种变异
  **都必须让判据变红**，恢复后必须复绿。

**新桥标准（`apps/bridge/`）**

- 信封必须带 `schema`（`sphere-bridge`）+ `version` + `ok` + **`code`**；
  `error` 是人话，`hint` 是可执行的下一步。界面按 `code` 分支，**不按 message 字符串**。
- 命令/动作清单**导出而非手抄**：`describe.commands()` 的键集合必须恒等于
  `query_app_state.COMMANDS`，`describe.actions()` 恒等于 `app_command.ACTIONS`。
  以前是 Python 与 JS **各写一份**（`query_app_state.py:225` vs `main.js:102`；
  `app_command.py:219` vs `main.js:255`），改一个键名 → JS 拿到 `undefined`、
  界面显示 0 条、退出码 0、**没有任何报错**。
- 判据在 `tests/selftest_bridge_contract.py`，含"临时塞一个假命令 → `describe`
  立刻包含它"的反向自证（证明真的是导出，不是 import 时缓存）。


---

## 6. 文档地图与权威顺序

| 文档 | 管什么 | 什么时候看 |
| ---- | ------ | ---------- |
| **`AGENTS.md`**（本文） | **唯一权威**：目录 / 命名 / 放置 / 依赖 / 提交 / 质量底线 | 进目录第一份 |
| `docs/README.md` | **文档统一总索引**：按受众与类别列出全部文档（公开 / 发布 / 内部治理 / 计划书 / 论文） | 想快速找文档 |
| `docs/项目总纲.md` | 项目是什么、文档怎么配合、术语 | 建立全局印象 |
| `docs/交接文档.md` | 现状、代码地图、**踩坑（最值钱）**、命令速查 | 动代码之前 |
| `docs/开发指南.md` | 环境、怎么加东西、方法论 | 要改代码 |
| `docs/界面技术选型论证.md` | **为什么主界面不换 WebView2 / Electron**、代价对照、该换的触发条件（命中两条才动） | 又想说"界面要不要重做"时，先看这份 |
| `docs/插件化架构.md` | **六个扩展点的注册表**（检测器 / 预测器 / 视频源 / 标定方法 / 导出 / 跟踪器）、七条规则、注入点（**已落地**） | 要新增一种实现 / 改出厂默认 |
| `docs/文件结构.md` | 目录逐项说明 | 不确定东西放哪 |
| `docs/数据标准.md` | seed / traj3d / visualization 的 JSON schema、坐标系、版本规则 | 接数据、写可视化、换格式 |
| `docs/3D查看器.md` | 读 visualization.json 的查看器用法/控件/限制 | 要看三维轨迹 |
| `docs/API.md` | 库的签名 / 返回 / 坑 | 调库 |
| `docs/用户手册.md` | 面向使用者的操作与排障 | 要跑起来 |
| `docs/真机标定操作清单.md` | **做真机标定前照着走**：门限、拒收文案、命令、别踩的坑 | **要动真机之前** |
| `docs/安装包制作与交接.md` | **打包/发版接手手册**：内嵌 Python 运行时构建、向导里的解释器选择与指针协议、已知坑表、真机验证清单、剩余事项 | **要出 setup.exe / 接手发版时** |
| `docs/计划书.md` | 目标、里程碑 M0–M8、风险 | 想知道还剩什么 |
| **`docs/待办清单.md`** | **"还有哪些活"的唯一来源**：每条 `B-NN` 带状态（open/doing/blocked/done/wontfix）、卡在什么、详情指路。状态**只认这里**，各章节只留细节 | **每次开工前**；要加/完成一项待办时 |
| `docs/planbooks/` | **一次工作的计划书**（范围/优先级/验收/明确不做） | 要开工时 |
| `docs/planbooks/2026-11-09_目录化数据管理.md` | **数据管理从"按时间排列"改成"分组目录树 \| 会话表"** 的计划书：`collections.json`（虚拟分组，用户数据）与 `index.json`（派生缓存）、递归枚举的剪枝规则、明确不做"物理搬目录"的四个理由 | 要动数据管理面板 / 会话枚举时 |

**优先级分两条，不要混成一张表**（同 `STC/standards/02-文档体系.md` §3）：

**事实优先级** —— "这东西现在实际是什么样"：

```
1. 代码与测试本身            ← 跑一遍就知道，最终事实
2. docs/主线.md              ← **阶段级**：链路通到哪一步、下一步做什么（六段状态 + 孤岛清单）
3. docs/待办清单.md          ← **条目级**：B-NN 谁在干、卡在什么、做完没有（**唯一待办来源**）
4. docs/交接文档.md §1       ← **快照**：按日期的模块状态；数字会过期，以磁盘上的 config/ 为准
5. README.md 状态表
6. 计划书.md / planbooks/     ← 目标与方案，状态可能滞后
```

> 第 2/3/4 不是"打架"，是**粒度不同**，各有各的回答：
> **主线**回答「链路通没通、下一步的顺序」；**待办清单**回答「下一件小事是什么、卡在什么、
> 做完没有」；**交接文档 §1** 回答「每个模块各自到什么程度」。
>
> ⚠️ **同一件事不要在几处各写一份状态** —— 状态写字两遍就必然矛盾（2026-10-27 就出现过：
> 主线说"状态以本文为准"、交接文档 §1 说"最常维护的状态"、待办清单说"唯一来源"）。
> 要写状态，先问：这是"链路阶段"、"条目"、还是"模块快照"？然后只写在该去的那一份。

**规范优先级** —— "这东西应该是什么样"：

```
1. 全局 ~/.dsh/AGENTS.md      ← 对所有项目生效（自动加载）
2. 本文 AGENTS.md             ← 本项目规则的唯一权威
3. STC/standards/             ← 通用规范
4. 其余文档                    ← 只是描述，不构成规范
```

> ⚠️ **代码与规范冲突 = 缺陷，不是"谁赢"的问题。**
> 必须改其中一方：改代码（代码错了）或改 `AGENTS.md`（规范过时了）。
> 问一句"这条规则现在还成立吗"即可判断。**不允许两者并存** ——
> 并存就是漂移的开始，而这正是本项目反复出现的头号问题。

> ⚠️ **待办状态单独有一条优先级**：只有 `docs/待办清单.md` 说了算。
> 各章节（§10.7 / §11.6 / §12.7 / §13.11 / §18.6 / §20.6 / 硬件待办）保留**细节与证据**，
> 但"这条还算不算待办、卡在什么、做完没有"一律查那张表。
> 理由：2026-10-27 实测 50 处待办标记散在 3000 行里，**互相滞后甚至矛盾**
> —— 同一个问题在两节里一"待办"一"已解释成因"，谁也没错，但没人能回答"现在还算不算"。
> 由 `check_standards.py` 的 **D 类**守着：新写一个"待办"章节而不登记，检查器直接红。

---

## 7. 质量底线：48 个回归测试

```powershell
run.bat test              # fast 档：自动跳过中位耗时 > 60s 的慢测试（当前名单见 --list）
run.bat test full         # 全套 48 个（改代码后必跑；串行约 5.8 分钟）
run.bat test full -j 6    # 同上但并行 6 路，约 3.4 分钟（结果与串行一致）
run.bat standards         # 规范落差自查（引用 / 来源 / 计数）
```

> **`-j N` 的三条约束**（`apps/run_tests.py` 的 `EXCLUSIVE` / `CONFLICT_GROUPS` 里写着原因）：
> ① `mutation_guards` **独占且最后**跑（它会临时改源码，和别人并行 = 别人在坏代码上跑）；
> ② `doc_facts` 与 `entrypoints` **互斥**（前者在 `docs/` 造坏引用探针，后者会跑 `check_standards`）；
> ③ 并行**不写** `timings.json`（抢 CPU 会污染快/慢分层）。

分层依据是**实测耗时**（`outputs/test_results/timings.json` 的中位数），不是写死的名单；
细节见 `apps/run_tests.py` 的文档串。

| 测试 | 守什么 |
| ---- | ------ |
| `selftest_ci_gate.py` | CI 门的自律：显式跳过机制不能被悄悄放宽 |
| `selftest_gui_budget.py` | GUI 预算自测：防止分窗重做之后又长回"一个窗口装全部" |
| `selftest_i18n_interactive.py` | **操作级**多语言判据（2026-11-25）：真点按钮、拦弹窗、切下拉、语言来回切 |
| `selftest_i18n_render.py` | 多语言**渲染级**判据：在 en-US 下真建窗口、注入报错、读控件文本；2026-11-26 起兼管 `i18n_guard` 反向自证与启动模式（配置安全默认、弹窗可见/双语、开发者才跑 guard）；2026-11-27 起兼管双模式策略矩阵（提示分层反向自证、诊断日志路径、未配置回落用户模式、用户门厅无 DEV 入口、真回调异常路由、任务失败提示两档） |
| `selftest_i18n_windows.py` | 全窗口**渲染级**多语言判据（2026-11-25）：12 个窗口在 en-US 下逐个真建、扫控件文本 |
| `selftest_installer_runtime.py` | 安装程序「内嵌 Python + 解释器选择 + 卸载勾选/停进程」链路的静态判据（CI / 无 GUI 也能跑） |
| `selftest_localization.py` | 新多语言映射系统（Unity 风格）判据 |
| `selftest_mono_calib.py` | 单目内参标定自测：合成棋盘回收内参 + **判定真的会红** |
| `selftest_package.py` | P2 打包层（自包含交付包）自测：目录包往返 / 标定逐字不变 / 三态 / 覆盖语义 |
| `selftest_plugins.py` | 插件注册表自测：清单唯一（R7）、未知名字报错（R3）、默认唯一（R4）、边界（R5） |
| `selftest_synthetic.py` | 单目全链路（三场景） |
| `selftest_camera_motion.py` | 相机自运动：迟滞状态机 + 位移换算方向；多目标关联（遮挡外推 / 半径法重识别 / 身份互换记账） |
| `selftest_camera_registry.py` | 摄像头设备管理（角色 / 「无关」清单） |
| `selftest_camera_quality.py` | 相机画质会诊（蒙雾 / 过曝 / 残帧） |
| `selftest_pair_source.py` | 成对取帧 + 同步偏移语义 |
| `selftest_stereo_calib.py` | 双目标定 |
| `selftest_stereo_pipeline.py` | 同步 + 配对 + 三角测量；S-G 平滑 / 3D Kalman / 深度融合 |
| `selftest_stereo_branch.py` | 双目整条链路 |
| `selftest_config_wiring.py` | 配置接线（每个配置项都必须真的被读） |
| `selftest_board_corner_order.py` | SB/经典检测器的角点顺序（= `rot180`）+ 标定守卫该盯物理量而非 RMS |
| `selftest_calib_facts.py` | 真机标定日志口径（拒收分布 / 基线 199.67 mm）+ 不可用不得保存 |
| `selftest_device90_sequence.py` | **中轴 90° 固定步距逐张采集（schema 2）端到端**：真实渲染棋盘像素图 + 真 OpenCV 检测（SB 整板 / `detect_saddle_lattice` 局部降级）闭环保 `solve_device90_sequence()` 与 `apps/calibrate_device90.py --session`。守「不同机械站位**绝不**被 `average_T` 当同一位姿平均」这条静默错误：整板闭环恢复旋转/基线/步距残差/导向轴方向；局部满屏无白边自动降级并标 `partial_subgrid` 与面内原点歧义；混合模式整板锚定 + 局部联合求解；负向（负步距 / A/B 不配对 / 错步距 / 错轴角 / 错内参尺寸 / 旧 schema 1 `z_mm` 拒转 / 纯退化拒收） |
| `selftest_session_index.py` | 数据管理的**数据层**（**69 个检查点**；其中 45 条是 2026-11-09 枚举收归那一轮的，D/E 追加第 13/14/15 节 +24 条）：集合树（三层嵌套 / 中文名 UTF-8 不转义 / 空目录不消失 / 坏 JSON 不回写成空配置）；**枚举口径 5 条**：① `candidate_session_dirs` == `discover_session_dirs(strict=True)` ② `list_sessions` 同一集合 ③ `recursive=False` 是 `recursive=True` 的**真**子集（临时树 `平行/<ts>` + `实验1/梨子/<ts>`）④ `candidate` 也看得到第 3 层 ⑤ `strict=True` 是 `strict=False` 的真子集；索引可重建（除 `built` 外逐键相同、`root` 不匹配返回 `None`）、sid 稳定（搬进 `parallel/` 不变）与撞车确定性（`same-id` / `same-id~2`）。**第 13 节**：22 份不可再生交付物逐一判「不能删」、`clean_junk` 第三道边界即使被勾推荐档也拒删、普通调试产物仍可删（保护未扩大化）、13 份走查自动产物未误列；**第 14 节**：5/3 两套保留份数、备份格式串只有 `apps/_common.py` 一份、逐字节备份与同秒撞车 `-2/-3`、`save_collections` 的 `.bak-*` 清理仍生效；**第 15 节**：冲突行提示「大角度 ⚠ 目录=parallel，记录=angled」、非冲突行不误报、与 `build_index` 的 `mode_conflict` 同源、真实数据唯一 1 处冲突且 `group` 未变。**反向自证**：枚举侧把 `candidate` 的 `recursive=True` 改回 `False` 只红第 ④ 条（真实数据没有第 3 层，靠临时树）；护栏侧「22 份伪装成可删 → 仍被拒删」「调用方再留第二份备份格式串 → 红」；没有新建 `selftest_*.py` |
| `selftest_doc_facts.py` | 测试清单与登记不退化；并跑一遍 `check_standards.py`（引用 / 来源 / 计数）；SBOM 生成器结构 / 过期检测 |
| `selftest_health_stats.py` | 运行健康度指标：采集 / 主循环 / 检测三个帧率分得开，`dropped` / `frame_age_ms` 语义 |
| `selftest_calib_provenance.py` | 角点出身：检测器可辨识 + 回退必须显式 + 一对之内禁止混用（两道守卫） |
| `selftest_entrypoints.py` | 三个启动入口（`.bat` / 图形 / 命令行）都调**同一个**测试运行器与规范检查器 |
| `selftest_viz_scale.py` | `viz.scale`：整张图的**所有叠加**都随画布一起缩放（不只是预测线） |
| `selftest_capture_health.py` | 采集健康度：**「相机没了」必须与「球没动」分得开**（`read_errors` / `stalled()`） |
| `selftest_camera_presence.py` | 没有相机时**必须立刻说清并指对方向**（判定可注入，沙箱里可跑全分支） |
| `selftest_api_kernel.py` | **新内核与旧实现逐项等价**（69 项）：`CalibQuality.code` 与旧中文 `grade` **双向一一对应**（建映射表并断言互逆）；中文「不可用」必须映射成 `insufficient` 之外的语义不得混；`check_frame.mean_brightness` 与旧 print 文案里解析出的数字差 < 1e-6；`open_pair` 无相机时不抛未捕获异常且 `on_event` 收到 `failed`；**反向自证** 三条变异（改映射表项 / 写非法 code / 删「不可用」）都必须变红，恢复后必须复绿。另含结构纪律：`sphere_tracker/api/` 里 **零 print、零 argparse.Namespace/from_args、零 import apps.**；公开名字只有 `__all__` 一份 |
| `selftest_bridge_contract.py` | **桥接契约**（83 项）：`Envelope.to_json()` 必含 `schema`/`version`/`ok`/`code`；`from_exception` 的 code 落进错误码表且 `error` 非空；`describe.commands()` 的键集合 **等于** `query_app_state.COMMANDS`、`actions()` **等于** `app_command.ACTIONS`（**导出而非手抄**）；**反向自证**：临时往 `COMMANDS` 塞一个假命令 → `describe` 立刻包含它、删掉立刻恢复，证明不是 import 时缓存；`spec()` 的 schema/version 与信封同源、命令表与直接调一致；旧实现 6 个关键文件仍在原位（未搬走未删） |
| `selftest_app_icon.py` | **Tk 图标真的设到窗口上**（不是只看资源存在）：`WM_GETICON` 读**顶层 HWND**（`winfo_id()` 是子窗口，对它发永远 0）；对照组不设时三种句柄全 0、设置后全非 0；并证明 **Toplevel 不继承**根窗图标（这正是以前漏的原因）。另含静态断言：三个独立 Tk root（启动模式窗 / 3D 查看器 / 数据管理）与门厅都调了身份函数 |
| `selftest_task_manager.py` | 任务管理器：能中断、**子进程树一起收干净**（「看着停了其实还在」是最难发现的） |
| `selftest_window_mode.py` | 窗口全屏：**所有**视频窗口都接上 `apps/_window.py`；Esc 在全屏时只退全屏、不关程序；不抢已用的键；**每个 Tk 窗口的标准标题栏三按钮**（§7.1）；**内容分区可拖动**（§7.2）；**GUI 验证必须点真按钮**（§7.3） |
| `selftest_highspeed.py` | 高帧率 / 高分辨率扩容的**不变量**（9 组 72 项）：自动协商梯子 `probe_order(None)` 与扩容前**逐项相同**（5K/8K 不进自动协商）、`DEFAULT`/`RECORD_DEFAULT` 是**对象引用**而非 `PROFILES[下标]`（源码扫描，剥注释后再扫）、`fps_type("29.97")` 不被截成 29、**24/30 fps 下门限逐项等于旧常量**（`default_max_skew_ms` 恒 60 ms、`config_for_fps` 恒 180/30）、带宽按**单路**判、`timestamp_tolerance_s` 固定 0.033 **不按帧率派生** |
| `selftest_electron_gentl_render.js` | **Electron 相机页必须渲染工业相机**（12 项，用 `node` 跑）：`renderCameras()` 以前只读 `data.devices`（Windows PnP 枚举），而 GenTL 设备不属于 Camera 设备类、也没有 OpenCV 编号 → **插着 Hikrobot 也一片空白**，用户只能回 Tk 相机管理找。判据用最小 DOM stub 加载**真实的** `electron/src/app.js`（不启动 Electron —— GUI 在无人值守环境起不来，但渲染逻辑可以单独验）：有 GenTL 设备时渲染出行、显示型号与 serial、身份是 `gentl:<serial>`（不伪造编号）、已绑定角色 pill 亮起、下拉框含工业相机、「开始预览」不被 `devices.length` 卡住、后端不可用时说出原因、老后端缺 `gentl` 键不崩 |
| `selftest_board_limits.py` | **标定板规格不设无依据的上限 + 大板不拖死界面**（14 项；2026-12-02 用户那块 37×30 内角点 / 15 mm 的板）：`BoardSpec._RANGES` 的上限从 30 提到 60 —— 30 只是当初"常见板不超过 30"的猜测，真正的物理约束只有"每方向 ≥3 才成格"，角点多的代价是**耗时**，该提示而不该替用户判定他的板非法（`cost_note()` 会说明并用 `--gate-width` 给出口）。**实测卡顿不是 Python 慢**：同为 1920 宽、`work_width=960`，8×5 是 28 ms/帧、37×30 是 81 ms/帧，每帧都检测就把循环拖到 12 fps；`capture_board` 改成按 `GATE_EVERY_S=0.2` 节流后 37×30 到 258 fps（**20.9x**），而按键/连稳/状态翻转仍立刻重算。反向自证：61 仍被拒、37×30 真能检出 1110 点、节流耗时必须比每帧检测小一个数量级。同一次变更还扫出 `gui_main.py` 三处硬编码 `3, 30`（AGENTS.md 自己警告过的"范围抄多份"），改成从 `BoardSpec._RANGES` 读 |
| `selftest_doc_claims.py` | **文档声称的值 = 代码实际的值**（63 项；B-25）。A–D 类查的是结构（文件在不在 / 计数对不对 / 待办登记没登记），查不出「`API.md` 说默认 `fusion`、代码是 `color`」这类**语义**漂移 —— 那种漂移每条单独看都"文档写得很清楚"，读者照着写就会用错，症状是"结果看着还行但不对"。做法：把 `docs/API.md` 里**本来就要维护的两张表**（插件成员/默认、配置默认值）与 `AGENTS.md §7` 的判据清单当可执行事实，真跑 `plugins.names/default()` 与 `dataclass()` 逐项比对；**散文不解析**（没有稳定形态，硬解只会写出爱误报的东西）。落地第一天抓到两处真漂移：`detector` 成员表少 `metal`/`generic`（文档 7 个、代码 9 个）、`CameraConfig.ball_diameter_m` 文档写 `0.04` 而代码是 `None`（后者**有意**不给默认数，写死会让单目深度按 1:1 错掉）。**反向自证是重点**：插件成员漂移 / 插件默认漂移 / 配置默认漂移 / 文档写了不存在的字段，四种都必须变红且**点名正确对象**；还原后必须重新变绿且文件逐字相同（`finally` + 断言） |
| `selftest_launcher_env.py` | **Python 探测只有一份产地 + 启动动画握手**（36 项；B-244）：`run.bat env` 输出机器可读的 `PY=`/`SOURCE=`/`VERSION=`/`OPENCV=`；`run.bat` 候选表**无重复行**且含 `ProgramData\anaconda3`（以前只有 Go 侧有）、bat 有 `python3` 而 Go 没有 —— 两边不一致会导致「exe 说没环境、bat 却启动成功」；**`main.go` 的 `pythonCandidates`/`probe` 已删除**（否则又是一份产地），`findPython` 改成读 `run.bat env` 的 `PY=` 行。另守失败语义：`legacy` 返回 **4**（以前恒 0，分不清成功与已废止）、`gui` 的 rc=2（单实例冲突）与 rc=3（提权被拒）各有专门说明 ——以前一律报「启动器异常退出」，用户看不出真实原因；登记环境失效时给警告与下一步（以前静默跳过）；主 GUI 路径提示日志位置。**Stage 3 新增**：用真实 Named Event 验证 `signal_splash_ready()` 真能把事件置为 signaled（含幂等/不存在事件名/无事件名静默），并构建无 manifest 的 asInvoker 测试 exe 跑真实启动链路 —— 静态守动画只在无参路径、`LockOSThread`、`CREATE_NO_WINDOW`，实测动画窗显现、握手后 launcher 退出码 0 且无残留进程、结束清理 GUI |
| `selftest_elevation.py` | **统一提权关口**（15 项；2026-12-01 用户裁决「提权是设计需要」）：`run.bat` 的模式按「**会不会开相机**」分两类 —— `gui/guiw/run/setup/check/precheck/calibrate/verify/diag/doctor` 必须申请提权，`install/test/standards/gate/i18n-guard/cli/legacy` 一律不提（`install` 尤其不能提：提权装出来的 conda 环境归 Administrators，普通账户之后反而用不了）；关口必须在 **Python 探测之前**；`--elevated` 幂等、`--no-elevate` 逃生门（排障时确认「是不是权限导致的」）；**与 electron 分支不重叠**（后者在关口之前就 `goto :do_electron`，否则会两次 UAC）。**验的是真实输出**：会提权的模式打印「本程序需要管理员权限」、不提权的打印「普通权限」提示 —— 比替换脚本片段可靠（那种探针两次都没插对位置）。**不验**「提权后真的是管理员」（那要 UAC 交互） |
| `selftest_single_instance.py` | **GUI 单实例锁真的挡得住**（10 项；B-147）：起三个进程实测「首个拿到锁 / 第二个被挡 / 前一个退出后能重拿」——只验实现存在是不够的，锁要真能互斥才有意义；并断言 `_claim_single_instance` 里**没有** `bind`/`socket`（**必须剥掉注释再查**：那段注释本身在解释「为什么不用端口」，全文匹配会命中它）；被挡住时 `run()` 必须返回 2 而不是 0（返 0 会让 `run.bat` 以为启动成功直接收工，用户只看到「打不开、自动退出」） |
| `selftest_gui_highspeed.py` | **GUI 能进高速双目档**（21 项；B-217）：`_actions.record_args` / `stereo_realtime_args` 接受 `high_speed` / `exposure_us`，且**只传开关、不抄数字**（预设唯一定义在 `stereo/pair_source.py`）；**默认 argv 逐字不变**（加功能不许悄悄改旧路径）；`--high-speed` / `--exposure-us` 是在**共享参数块** `_common.add_stereo_source_args()` 里声明的，判据必须查那里 + 确认入口调了它（只 grep 脚本正文会得到假红）；**反向自证** `calibrate_stereo.py` 是离线读图、从不读 `args.high_speed`，`_actions.calibrate_args` 也不许传它 —— 防止有人照待办描述给离线工具加无意义开关 |
| `selftest_multi_entry.py` | **多端一致性**（35 项）：`ball_kind` 语义在离线/实时两个入口一致（空值→specular 的旧会话兼容**不许改**、metal→specular、plastic→保留 color）；**反向自证** 不写 `ball_kind` 时离线确实改判（证明判据不空转）；实时 `_write_seeds` 必须带合法值（`color`/`motion`→`plastic`，不写检测器名）；往返验证实时写出的 seeds.json 被离线读回后检测器不变；另钉住两处**有意差异**（离线极线门限 2.5 vs 实时 4×RMS、detect_width 0 vs 960）必须可查不许悄悄漂；**实时保存会话**（2026-12-13 卡 1）：默认 argv 无 `--no-save-session` 且真实 `parse_args` 得 `save_session=True`，勾「本次不保存会话」后 argv 带该开关且解析为 `False`（其余参数逐项不变），按钮/帮助/i18n 不再声称"不落盘"且开关真的接到 `stereo_realtime_args` |
| `selftest_gentl_modes.py` | **工业相机档位决策 + 静默失败消费**（50 项，纯逻辑不需要硬件）：`resolve_request()` 的优先级（高速预设 > 显式宽高 > 标定档 > 档案档 > 相机最大）、只给宽不给高时视为没给、`check_consistency()` 给的是可执行修法（不是笼统的 `--width`）；**反向自证** 旧行为「非高速档丢弃 `--width/--height`」已删除且新行为真生效（用替身捕获 `PairSource` 的实参）；`open_camera_source` 真的透传 `exposure_us`（以前签名里根本没这个参数）；`HarvesterSource.rejected` 在录制/拍图/双目三处都有人读，且库层与 `apps/_gentl_report` 的 critical 节点清单逐项一致 |
| `selftest_taskbar_icon.py` | **任务栏图标来自 exe 本身**（2026-11-26 用户第三次报还是羽毛）：前两轮修的都是窗口图标（`WM_GETICON` 非 0、抠出像素确实是靛蓝球），但任务栏仍显示 Python 羽毛 —— 因为任务栏优先用 **AUMID 匹配的快捷方式 → 进程 exe 的图标**，窗口图标排在其后。本机是外部 conda（`kind=adopted`），GUI 由 `pythonw.exe` 跑 → 羽毛。判据：① `make_app_exe.py` 真的用 `BeginUpdateResourceW` 写 `RT_GROUP_ICON`；② 「已是最新」按**图标内容**判断（复制出来的 exe 与源同大小同 mtime，用那两个判据会让补丁永不执行）；③ 工具不调 Python 回调的 `EnumResourceNamesW`（Python 3.14 下 `_PyThreadState_Attach` 直接 abort）；④ `run.bat` 用延迟展开 `!SM_DIR!`（`for` 块内 `%SM_DIR%` 会展开成空值）；⑤ **实测** `SphereMotion.exe` 的 `SHGetFileInfo` 中心像素是靛蓝球、`pythonw.exe` 的不是（对照证明判据不空转） |
| `selftest_camera_capabilities.py` | **能力查询 TTL 缓存 + 模式缓存 `device_id` 跨索引命中**（22 项，无硬件依赖）：`clear_capability_cache` 导出、TTL 内免重复查询、monkeypatch 后端自动失效、TTL 到期刷新、索引命中跳过枚举；`device:<id>` 与编号双键保存、USB 索引漂移仍命中、跨设备旧编号拒绝、`_drop_mode_cache` 双键作废 |
| `selftest_mutation_guards.py` | **变异自证总集**：把 13 处"当初的缺陷"逐个放回去，证明对应判据**真的会红**（改源码前有备份/恢复 + SHA256 校验；锚点不唯一就跳过）。**慢**，属 full 档 |

**判定口径**：每个都打印 `判定结果：全部通过`，且退出码 `0`。
`[跳过]` 也算通过（缺可选依赖 / 无相机时），但**跳过 ≠ 验证过**。

**改动后跑全套；只改文档跑一个轻量的即可。**

### 7.1 每个 GUI 窗口必须是「标准窗口」：最小化 / 最大化 / 关闭

> 2026-11-07 用户给了一张标题栏截图（— / □ / ×），要求**每个 GUI 窗口都要有这三个功能**。
> 这条是界面硬规则，不是偏好；新开一个窗口就得满足，不允许"这个小对话框例外"。

适用范围：`apps/` 下**所有** `tk.Tk` / `tk.Toplevel`（主窗口、门厅、四个模式窗、
控制台、工作台、工具台，以及所有选择器 / 管理器 / 临时对话框）。

| 禁止 | 为什么（Windows 实测） | 要什么效果就改用什么 |
| ---- | ---------------------- | -------------------- |
| `transient(parent)` | Toplevel 被降成工具窗口，`WS_MINIMIZEBOX` / `WS_MAXIMIZEBOX` 同时消失，标题栏只剩 ×，也不进任务栏 | 想置前用 `lift()`；想防重复打开用单例（`_open_*` 里查已有窗口） |
| `resizable(False, ...)` | 最大化按钮灰掉（样式位同样被清掉） | 一律 `resizable(True, True)`；内容怕被拉伸就用布局的 `weight` / 最小尺寸，别锁窗口 |
| `overrideredirect(True)`、`-toolwindow` | 整个系统标题栏消失，三个功能一个都没有 | 不许用；要无边框请用别的方案并先改本规则 |
| `grab_set()`（全局抓取） | 窗口最小化之后主窗口整个点不动，看起来像卡死 —— 等于"能按下去但用不了" | `wait_window()` 可以保留（不抓取时 Tk 事件循环仍活着，主窗口照样能点）；重复打开由单例挡住 |

判据在 `selftest_window_mode.py` §11，两层都要过：

1. **静态**：AST 扫 `apps/*.py`，不允许出现上面四种调用（比字符串，注释里提到不算）；
2. **运行时**：实例化能开的每一个窗口，用 Win32 `GetAncestor(hwnd, GA_ROOT)` +
   `GetWindowLongW` 读 `GWL_STYLE` / `GWL_EXSTYLE`，断言 `WS_MINIMIZEBOX`、
   `WS_MAXIMIZEBOX`、`WS_SYSMENU` 三个位都在，`WS_EX_TOOLWINDOW` 不在；
   非 Windows 或无显示环境必须**明说"本节没验证"**，不许静默算通过。

已按这条规则修过的窗口（可作参考实现）：`junk_dialog.py`、`cleanup_dialog.py`
（含 `TrashDialog`）、`help_window.py`，以及 2026-11-07 补的 `fov_dialog.py`、
`profile_dialog.py`、`seed_picker.py`、`cameras_dialog.py`、`data_manager.py`、
`gui_main.py`（已废止，仅存档）、`_gui_stereo.py::_ask_stereo_mode`。

### 7.2 GUI 分区必须可以拖动

> 2026-11-07 用户截图：相机管理里预览卡片把上方内容挡住了，而且左右两块拉不动。
> 原话：「对于每个 GUI 界面，如果有分区都要做成可以拖动的」。

**分区的定义**：一个窗口里出现两个及以上**内容区**并排或上下（列表 + 详情、
设备表 + 预览网格、多视图对比）。以下**不算**分区，仍用 `pack` / `grid`：

* 一行里的标签 + 输入框 + 单位（行内控件排布）；
* 按钮栏 / 工具栏；
* 内容控件旁边的滚动条。

| 规则 | 说明 |
| ---- | ---- |
| 分区容器必须用 `ttk.PanedWindow`（`orient="horizontal"` / `"vertical"`） | sash 可拖；用 `add(pane, weight=...)` 分配初始比例，必要时 `sashpos()` 给初始值 |
| **禁止**用固定 `pack(side="left"/"right")` 拼两个内容区 | 内容一变长就互相遮挡，用户也没法把窄的那边拉宽 |
| 分区里的长文本不许撑高容器 | 固定高度 + 摘要（双击看全文）/ 滚动条；否则卡片会压住相邻的分区 |
| 嵌套分区照样用嵌套 `ttk.PanedWindow` | 参考 `data_manager.py`（垂直套水平） |

已按这条规则实现的窗口（可作参考）：`data_manager.py`（嵌套）、`help_window.py`、
`view_3d.py`（多视图）、`cameras_dialog.py`（设备表 | 预览网格）。

判据在 `selftest_window_mode.py` §12：静态列出**有内容分区**的窗口并逐个断言
`ttk.PanedWindow`；运行时真的调 `sashpos()` 改一次位置再读回，证明 sash 可拖。
反证：把其中一个换回普通 `ttk.Frame` → 判据必须变红。

### 7.3 GUI 验证必须是真的：从入口点进去、点真按钮、看用户看得见的结果

> 2026-11-07 用户第五次报障，原话：「我怀疑是 GUI 对应按钮的工作流有问题，
> 你不是真的靠按钮来执行的命令」。**他是对的**：相机管理里 Treeview 默认没有
> 选中行，按钮依赖"当前选中"，所以点下去只回一行小字。前面几轮我全是
> `dlg._preview_all()` 直接调方法验证，按钮和它的前置条件一次都没被走过。

适用范围：**一切"用户在界面上能做"的功能验证**。库层纯函数（标定解算、三角测量、
坐标变换等没有对应按钮的）不在此列 —— 它们没有可点的东西。

| 必须 | 不许 |
| ---- | ---- |
| 从**真实入口**进：点「换相机…」「装置档案」「工具」等入口按钮，让窗口由产品代码自己开出来 | `CamerasDialog(app)` / `MonoWindow(app)` 直接 new 一个窗口当作"验证通过" |
| 功能动作走**控件自己的命令**：`button.invoke()`、`Combobox`/`Checkbutton` 的 `.set()` + 事件、`tree.selection_set()` 后点按钮 | 直接调 `dlg._start_preview()` / `dlg._preview_all()` / `win._on_calibrated()` 这类内部方法绕过前置条件 |
| 断言**用户看得见的结果**：控件文字、卡片数、状态条、`winfo_ismapped()`、走查截图 | 只断言内部变量或只查源码字符串就宣称"功能正常" |
| 每个可点控件至少被点过一次（走查工具机械保证） | 用"源码里存在这个函数"代替"这个按钮真的能点" |
| 硬件类动作允许跳过，但必须打印「跳过 ≠ 验证过」并说明哪一层没验 | 把跳过算成通过 |

**走查（`apps/tools/gui_walkthrough.py`）是这条规则的执行工具**：它像用户那样点按钮、
截图、量裁切。改完任何 GUI，必须重新生成走查产物；`selftest_window_mode.py` §9
会比对指纹，过期的产物会被判"没验证"。

判据在 `selftest_window_mode.py` §13：走查报告里必须能找到"相机管理 · 点「预览这台」"
这类**动作型**步骤（不是只"观察"）；测试代码里必须存在足量的 `.invoke()`；两条反证
（把走查里的点击退化成观察、把 `.invoke()` 全去掉）都必须变红。

**方法论备忘录**：这轮还试过"替换实例方法再点按钮"来验接线 —— 不成立。Tk 的 button
在构造时就把 bound method 存进 Tcl 命令，替换 Python 属性对它无效；测试里点「关闭」
真的把窗口关掉了。所以验证按钮只能用**行为**，不能用替换法。

**做不到点按钮时怎么办（硬条款）**：如果当前环境没有 UI 自动化能力（无
`pywinauto`、`SendMessage` 投递的点击 Tk 不认、真实鼠标抢不到焦点），**必须明说
"这一条我没有真的点过"**，并写清试过哪些手段、卡在哪一步。**不许**用
`dlg._xxx()` 直接调方法来冒充"点过按钮"，也不许把"窗口能打开"说成"按钮能用"。
做不到就说做不到 —— 这是本规则唯一允许的降级方式。

### 7.4 判据必须**无人值守**：不弹窗、不弹 UAC、不等人

> 2026-12-02 用户报障，原话：「有很多测试打开了窗口不会自动关闭」，
> 「还有一些是被安全策略阻挡了，需要手动确认」。**这不是环境问题，是判据设计错了。**

一个判据的职责是**在行为退化时失败，并且全程不需要人**。
需要人点一下才能继续的东西不叫判据，叫手动检查清单 ——
那种情况应当打印 `[跳过]` 并写明"这一层没验证"，而不是弹个窗口等用户。

| 现象 | 根因（都实测过） | 正确做法 |
| --- | --- | --- |
| 跑测试时屏幕上冒出十几个窗口、抢焦点 | 为了让 `winfo_width()` 有真值必须"已映射"，于是 `deiconify(); lift()` | `tests/_tksafe.py`：**映射但不可见**（`-alpha 0` + `+30000+30000`，构造时就设） |
| 窗口一直开着不关，还留下 `view_3d.py` 子进程 | 判据 `btn.invoke()` 点了会起任务的按钮，真的 spawn | 在**起进程那一层**打桩（`TaskRunner.start` / `subprocess.Popen` / `os.startfile`），本判据只验文案 |
| 弹 UAC 等用户确认 | 判据直接跑 `run.bat gui/check/electron` 来验"会不会提权" | 只验**决策**：`run.bat elevation-plan <mode>` → `ELEVATE=yes|no`，零副作用 |
| 判据挂在 `mainloop()` / `wait_window` | 那是等用户操作，自动化里永不返回 | 用 `update()` / `update_idletasks()` |

**判据本身有护栏**：
* `selftest_window_mode.py` §16 —— AST 扫 `tests/`：每个 `tk.Tk()`/`App()` 都要有
  `withdraw()` 或 `_tksafe.install()`；禁止 `mainloop`/`wait_window`/`grab_set`；
  并**运行时**证明 `_tksafe` 是"已映射 + alpha=0 + 屏幕外"（防它哪天被改成
  `withdraw()`，让所有布局判据退化成量 1x1 还全绿）。
* `selftest_elevation.py` §5 —— `tests/` 里不许出现会提权的 `run.bat` 模式
  （含 `electron`：它有自己一套提权，不走统一关口）。

**外部实测口径**（不靠判据自己说）：`EnumWindows` + `IsWindowVisible` +
`GetLayeredWindowAttributes`，并**按进程创建时间过滤**掉用户自己开着的窗口 ——
只看"本次测试期间新建、且不是全透明"的窗口。实测 9 个 GUI 判据全程 0 个。

### 7.5 测试与业务代码严格分离（2026-12-03 架构铁律）

> 蓝本见 `docs/planbooks/2026-12-03_项目代码管理架构重构计划.md`。

1. **标准 `src/` 布局 + 业务目录零测试代码**：核心业务库（`src/sphere_tracker/`、`src/calib/`、`src/stereo/`，由根目录 `pyproject.toml` 声明）与 `apps/` 内**禁止**定义内联 `def _self_test()` / `def self_test()`；大角度三模块原有的 600 行内联单测已迁出至 `tests/_angled_unit.py`。
2. **禁止反向依赖与界面侵入核心**：核心业务库（`src/sphere_tracker/`、`src/calib/`、`src/stereo/`）内**禁止** `import tests`、`apps`、`scripts` 或 `tkinter`。
3. **测试运行器归属 `tests/` + 四层分级**：唯一实现在 `tests/runner.py`（支持 `run.bat test unit|pipeline|gui|contract` 与 `fast`/`full`，全部 48 个测试均须归入 `TEST_TIERS` 四层架构）；`apps/run_tests.py` 仅保留兼容转发垫片直至后续阶段退役。
4. **应用层与工程层边界**：`apps/gui/`（延迟导出 Tk 界面层）、`apps/cli/`（21 个 CLI 入口目录）与 `scripts/dev/`、`scripts/release/`（研发门禁与发布打包，不进用户安装包）明确分层。
5. **可执行守卫**：上述条款由 `tests/selftest_ci_gate.py` 用 AST 自动检查，违者直接红灯。

---

## 8. 提交与分支规范（LTS）

- **commit message 用英文**，`type: 简洁描述变更意图`。
  type ∈ `feat` / `fix` / `refactor` / `test` / `perf` / `docs` / `chore` / `style`。
- **一个 bug 一个提交**；重构与修 bug 不混。
- **`main` 只放已验收的 LTS**：禁止直接开发/直接提交。
  - 旧成熟版 = `v1.0-lts` / `2945252`（`lts/1080`）；
  - 新相机开发 = `dev/hd-camera`（当前分支）；
  - 功能/修复从 dev 切 `feature/*` / `fix/*`，合回 dev；
  - 发布候选走 `release/*`，验收通过后**必须征询用户批准**，才能合并 `main` 并打 `vX.Y.Z-lts`。
- 合并前门禁：全量测试 27/27、`check_standards`、独立 Critic、真机证据、交接/决策文档。
- **`git push` 只在用户明确要求时执行**（仅用于跨设备同步）。
- 提交前必须：跑验证 → 工作区干净 → 无密钥。
- 详细规则：`docs/Git分支与发布规范.md`。

---

## 9. 明确不做 / 已知边界（避免重复讨论）

- **不解析散文来查文档漂移**（2026-12-01，B-25 落地时定）：`check_doc_claims`
  只认**表格**（`docs/API.md` 的插件表 / 配置默认值表、`AGENTS.md §7` 的判据表），
  不解析"默认是 fusion"这类自由文本。理由：散文没有稳定形态，
  为它写解析器只会得到一个**脆弱且爱误报**的东西 —— 误报几次之后，
  所有人都会开始忽略整条检查，那比没有检查更糟。
  **要做新的一类语义检查，先确认那个事实有没有稳定形态**；
  没有就先把文档改成表格，再让它可执行。
- **不改模块划分**：分层已审计通过，只做清理不做重排。
- **`apps/` 私有模块已 19 个，仍不建包**（2026-10-28 议，2026-11-04 复核）：
  原定"超过 12 个再议"，到了那个点**议的结论是先不动**；本次为会话分区新增
  `_stereo_layout.py` / `_stereo_sessions.py`，19 个了，复核结论仍是**先不动**。
  判据：建 `apps/gui/` 要同步改 `from apps._gui_xxx import ...` 的调用点、
  以及 `selftest_entrypoints` 里"扫 `apps/_gui_*.py` 全体"的 glob 假设 ——
  换来的是目录齐整，代价是一次必然的引用漂移，而且会和"功能改动"混在同一次
  提交里，出问题难归因。真正的边界是**每个文件只做一件事**（现在满足：
  控件层 / 任务层 / 外壳 / 控制台 / 单目窗 / 双目窗 / 会话布局 / 会话动作各自独立），
  不是"文件放在哪个目录"。
  **何时再议：下一次专门做"模块重排"的改动时**（不与功能改动混在一起）——
  这条从"按数量触发"改成"按机会触发"，是因为数量已经到了、但每次都被
  "别和功能混"这个更硬的理由挡住，把规则改成与实际一致，才好判断。
- **经典界面已废止（2026-11-20 用户裁决）**：新 GUI 已覆盖完整流程。
  三个入口全部关闭 —— 门厅按钮「经典界面（已废止）」只弹提示、不起任务；
  `apps/gui_main.py --legacy` 打印说明并返回 2；`run.bat legacy` 只打印提示；
  `apps/_actions.legacy_gui()` 已删除。
  **不要把它重新接回任何入口**；要恢复必须先改 `docs/决策记录.md` 的 2026-11-20
  决策并补独立 Critic 判据。判据：`selftest_gui_budget._legacy_deprecation_checks`。
- **旧经典 Launcher 封存到 `legacy/gui_main_classic.py`（2026-12-04 用户裁决）**：
  把 2026-11-20 的"入口废止"升级为"代码封存"—— 旧 `Launcher`（~3000 行）整体搬到
  `legacy/gui_main_classic.py` 只作存档，**任何入口 / 界面 / 运行期代码都不 import 它**；
  `apps/gui_main.py` 只保留两件事：①默认启动新 GUI；②`--legacy` 打印废止说明并返回 2，
  不再承载任何旧窗口实现。**旧窗口专属的回归测试随封存一起取消**（如
  `selftest_launcher_params` 里 `Launcher()` 的段落、`selftest_task_manager` 中针对旧
  任务表的断言）—— 它们守的对象已不存在；保留的是"入口不可达"类判据。
  B-102（删旧 Launcher）从 `wontfix` 转为可执行，状态只在 `docs/待办清单.md` 登记。
  **先规范后代码**：本轮只改规范（本文 + `docs/决策记录.md`），搬文件/改测试是后续独立提交。
- **不把 `docs/` 再分目录**：会打断几十处交叉引用，收益只是"好看"。
- **不做大范围样板统一**（ROOT 引导 25 处、`make_scratch_dir` 3 份）：
  纯样式，动 20+ 文件换整洁，风险大于收益。**记录在案，不假装不存在。**
- **三维可视化**：已有 `apps/view_3d.py` 读 `visualization.json`（离线、相机系）；
  缺**世界系**变换、实时 3D 面板和 Unity/网页版本。3D 平滑/Kalman 有库但未接主流程。
- **真机标定**：已跑通。**2026-11-10 起标定按装置档案落盘**——`--out` 缺省跟随
  激活档案的 `calibration_path`（`apps/calibrate_stereo.py`），于是平行装置与 90° 装置
  各存各的，换装置重标不会互相覆盖；顶层那份只剩"档案没配标定路径"时的回落作用。
  最新一次 **2026-10-24 17:34**（当时仍写顶层）：基线 123.99 mm、整体 RMS 0.770 px、
  极线 0.584 px、有效 39/40 对，判定"**可用 —— 满足三维重建要求**"。
  **数值一律以当前装置档案指向的那份标定为准**，本文只做指引。
  早先 2026-10-19 那次（基线 64.60 mm、RMS 0.950 px、判"勉强可用"）已被取代。
  **数值随每次重标而变 —— 别抄这里的。**
  极线离验收线（0.3 px）还差一倍，**要提精度得按报告建议重拍** ——
  这是当前最值得做的一件事，细节见 `docs/交接文档.md` §13.2。
- 🔴 **相机层三层根因（2026-10-18 查清，排障从这三条查起）**：
  ① 其中一台 aoni 在 **MSMF 下只认 1920×1080** —— 请求 640×480/1280×720 会
  "打开成功但一帧都拿不到"（这是"相机消失"最常见的原因）；
  ② 同一台**首帧要 ~23 秒**（另一台 ~2 秒），所以"等 3 秒就判死"会误杀好相机
  （`CameraSource.first_frame_timeout_s`）；
  ③ 设备会被置为无效（`-2147483638`），**只能物理拔插**恢复，
  代码侧只能如实报错并给步骤。
  **判据**：`python apps/tools/cameras.py probe --backends msmf` 要两台都 ✅。
  完整记录见 `docs/交接文档.md` §10.15；反复错误清单见 §10.16。
- **相机可用性是浮动的**：同一台相机在两个后端之间会来回翻（MSMF 好/DSHOW 黑，
  或反过来），还会出现"能打开但每帧恒为纯黑"。
  **看到黑屏先问"这台是哪台"**（内置相机被遮住就是黑的），再问"它怎么坏了"（坑 37）。
  排查用 `python apps/tools/cameras.py doctor`（真开一遍，只报告不改配置）。
- 🔴 **索引与标签的对应关系，只在 `INDEX_BACKEND`（MSMF）内成立 —— 不许按索引换后端。**
  本项目所有 `#N` 标签来自 **PnP 枚举**，而 `cv2.VideoCapture(N, backend)` 用的是
  **后端自己的枚举**。实测本机：**MSMF 与 PnP 一致；DSHOW 整体错位**
  （DSHOW `#1` = 笔记本内置、`#2` 才是外接 aoni）。
  所以**给单个索引换后端 = 标签贴到另一台相机上**，用户会据此绑错角色。
  - `identify` / `doctor`：**整场只用一个后端**（默认 MSMF），打不开就说打不开、跳过；
    绝不"换个后端试试"。
  - `PairSource.from_args`：索引来自**角色名/auto**（PnP 位次）时锁死 MSMF；
    `--backend dshow` 与角色名**不能一起用**，想用必须显式给数字编号。
  - **这是 2026-10-18 我改出来的生产级 bug 的教训**（用户原话："aoni 被识别成了
    aoni 和 integrated 相机"）。当时我的理由是"错位人一眼能看出来" ——
    **错的**：两台 aoni 长得一样，人根本分不出来。详见 `docs/交接文档.md` §10.13。
  - 注意 `pick_backend_for_device()` 仍然存在且有用（回答"这台设备能不能出图"），
    但**不能拿它给"PnP 位次得来的索引"挑后端**。
- 🔴 **`#N` 与设备名字的对应关系是"推测"，永远不许当事实写。**
  `cv2.VideoCapture` **只按编号打开，名字不参与**；而"编号 N ↔ 设备列表第 N 台"
  这条假设，**在两台同型号相机之间无法被程序证明**（同 VID/PID、同分辨率、同画面特征）。
  用户实测就撞过："命名为 right 的相机，画面上是 left"（2026-10-18 第二次纠正）。
  - 所以预览标签必须写「**推测**」（`_preview_label()`，守它的判据在第 17 节）；
  - **可靠路径是 `pin <role> name:"<完整名字>"`** —— 按名字解析到身份，
    **不开相机、不碰编号**，不可能左右颠倒；
  - **"改名字" ≠ "告诉程序用哪台"**：改名只改 Windows 的 FriendlyName，
    帮我们认设备，不改变按编号打开的事实。
  - **教训**：我曾用"内置相机会黑屏"这一个可区分点，外推出"整个枚举顺序都对" ——
    **弱证据撑强结论**，与 §9 那条 `s²` 教训同型。遇到"同型号设备排序"，
    **要么承认不可知，要么让用户目视/按名字指定。** 详见 `docs/交接文档.md` §10.14。
- 🔴 **`#N` 是 PnP 枚举位次，不是 OpenCV 采集索引（2026-11-20 契约）**：
  `cv2.VideoCapture` 只认采集索引。角色按设备身份（identity）绑定；真正打开用
  `role.capture_index`。未实测（`null`）时 `resolve_role` **拒绝猜**，报错指到
  `cameras.py identify`，**绝不回退 `entry.order`**；`identify` 写实测值，
  `pin <role> capture-index:N` 可在已确认时落地。角色带 `location`（床 / 阳台门）
  用于人工核对；`settings.virtual_names`（vivo / 原子笔记 / OBS / …）命中的虚拟摄像机
  不参与绑定，phantom 索引命中必须告警。判据：`selftest_camera_registry.py`
  （缺 `capture_index` 必拒、check 报危险、virtual 不绑定、location 往返、对话框列）。
- **Hikrobot USB3 Vision（Harvester/GenTL）是身份寻址，不是第三种 OpenCV 编号**：
  角色 `backend="gentl"` + `serial`；`capture_index` 必须为 `null`。由
  `sphere_tracker/harvester_camera.py` 通过 Harvesters + MVS
  `MvProducerU3V.cti` 打开，`PairSource` / `record_stereo` / `capture_board`
  全部按 serial 走，**不许**把 GenTL 设备塞进 `#N` 或 MSMF/DSHOW 索引。
  首次识别由「相机设备」列出 serial，用户手动设为左/右；默认用相机最高
  分辨率和最高帧率。MVS/Harvesters 是可选外部依赖，不打包进安装包；
  判据：`selftest_camera_registry.py` 与 `selftest_pair_source.py` 的 gentl 段。
- **不做"相机名对不上就自动按名字找回"**（2026-10-18 已决策，**别再提**）：
  两台相机已改名成 `…left` / `…right`（**名字唯一**），所以"按名字兜底"技术上可行 ——
  **但明确不做**。理由：自动兜底省的是几十秒的 `identify`，赌的是**静默用错相机**
  （左右一换，标定的 R/T 全废且画面看不出异常）。**代价不对称，宁可报错让人确认。**
  换 USB 口后 `check` 报"解析失败" + 给出下一步，是**有意的正确行为**，不是缺陷。
  `_match_entry()` 的硬规则 2（绑过身份不许退回名字）**不要删** ——
  它防的是"名字可能撞"这个**状态**，不是这台机器当前叫什么。见 `docs/交接文档.md` §10.12。
- **不要用"合成真值漂亮"推断"真机可用"** —— 这是本项目最贵的教训，
  已经踩过至少两次（位移换算 s² 被合成场景完整盖住）。

---

## 10. 待办与债务

**只在这里放指针，不复制内容**（复制就是下一次漂移的种子）：

- 当前状态与未完成项 → `docs/交接文档.md` §1、§8
- 已知未修的问题清单 → `docs/交接文档.md` §10.7
- 里程碑与验收标准 → `docs/计划书.md`

---

## 11. 子 agent 协作（主 agent 的责任）

**主 agent 对可拆分、低耦合、机械/调研/验证型的任务，必须主动开子 agent**，
不要把所有搜索、逐文件审计、独立小工具都塞进主上下文。全局规则见
`~/.dsh/AGENTS.md` §十三；这里是本项目的落地边界。

### 11.1 本项目适合委托的

| 任务 | 允许写哪里 | 验收 |
| ---- | ---------- | ---- |
| 交接文档/引用审计 | 只读，**不改文件** | 逐条给出位置、事实、证据 |
| 3D 查看器/导出器/预览器 | 新文件（如 `apps/view_3d.py`） | `--check` + 真实会话跑通 + 截图 |
| 检测器基准/标注 | `outputs/agent_*` 草稿 | 命中率、误检、叠加图、失败模式 |
| 独立模块首版 | 指定单文件 | 主 agent 复核 + 回归测试 |
| 批量验证 | 隔离目录 | 命令+输出+退出码 |

### 11.2 必须主 agent 自己做

- 修改 `AGENTS.md`、`docs/数据标准.md` 等**契约**；
- 跨模块架构取舍、最终验收、`git commit`；
- 会与主 agent 同时写同一文件的改动；
- 用户当前对话的最终结论。

### 11.3 派发合同（缺一不可）

1. **目标 + 验收命令/产物**；
2. **只允许改哪些路径**；默认禁止改 `AGENTS.md`、测试数量、已有契约；
3. 输入数据/输出目录；
4. 失败/超时兜底（主 agent 接手或明确报告缺口）；
5. 返回：文件、命令+输出+退出码、截图/产物、剩余限制；
6. **并发与限流**（全局 §13.6，2026-10-27 补）：同时活跃的子 agent **默认 ≤3**，
   同批至少错峰 30 s，长任务（>5 min）减半；撞 **429 时先看产物**——
   已落盘就收下不重试，未落盘才改期或换手段；一个撞限流，主 agent 立即暂停未发出的派发。
   派发的 Deadline 一律写成"N 分钟出**骨架文件**"，不接受"最后一次性交付"。

### 11.4 并行与验收

- 只读任务可并行；写任务按文件隔离；
- 子 agent 的“完成”不是事实：主 agent 必须看产物、跑集成测试、再提交；
- 没有产物/命令输出的“完成”按未验证处理；
- 在 `docs/交接文档.md` 记录派了谁、边界、采纳/拒绝理由。

### 11.5 工具边界

本会话没有 `teams` 插件；用 `subagent` / `workflow` 实现并行。
没有子 agent 工具时主 agent 自己做，**不许假装调用**。

### 11.6 团队角色（全局 §十五 的项目落地）

所有派发必须遵守全局 `~/.dsh/AGENTS.md` §十五；本项目只补充映射，不复制：

| 角色 | 本项目默认谁 |
| --- | --- |
| **Leader** | 主 agent（拆任务、定接口、集成、验收、commit） |
| **Executor / Specialist** | 子 agent（GUI、标定/几何、录制、检测、文档各一条线） |
| **Critic / Verifier** | 独立子 agent，默认只读；**不能由实现者兼** |
| **Arbiter** | 低/中风险主 agent；硬件/4K/数据/权限风险交给用户 |
| **Human** | 用户；物理标定/接线/换硬件、不可逆操作、权限/规则变更必须批准；**常规 FPS/吞吐/回归/日志由团队执行** |
| **Memory** | 负责更新 `docs/交接文档.md` / `docs/决策记录.md` 的子 agent |

硬规则：

- 每次派发写清 `Role / Goal / Allowed / Forbidden / Acceptance / Deadline / Conflict / Reuse / Return`；
- 同一文件同一时间只有一个写者；Critic 只读；Critic 不得与实现者合并，即使极小文案也要非实现者签字；
- 代码/契约变更的“通过”必须由独立 Critic 给出 `PASS/FAIL/BLOCKED`；Critic 若参与修复，必须换另一个 Critic 复评；
- 主 agent 不把“子 agent 说完成”当验收，必须看产物、跑集成测试、自己提交；
- 复用已有 agent：同一领域/上下文优先用原 id，记录“复用/新建 + 理由”；
- 高风险/不可逆操作先问用户，不转嫁给子 agent；
- **不把常规验证转嫁给用户**：FPS、吞吐、回归、日志、静态检查由团队跑；
  只有物理操作/标定、不可逆决策、权限升级才请用户。
- **Leader 默认不亲自跑**：doctor/probe、硬件基准、全量测试、文档搬运；
  这些派给 Specialist/Verifier/Memory。Leader 只做契约、集成小补丁、审阅、commit 和汇报。

> 2026-10-23 用户明确指定主 agent 为 Leader，并批准把本规则写入全局 §十五。

### 11.7 原理可行性审查（范式审计）——硬条款

**起因（2026-10-24 用户批评，必须记住）**：90° 双目改造做完、三轮 Critic 全 PASS 之后，
标定核心仍然是 `stereoCalibrate` 联合求解 + `stereoRectify`——**这两个 API 的前提分别是
"两路有充分共视"和"光轴近似平行"**，在 90° 装置上都不成立。
Critic 每轮审的都是"代码有没有按 spec 实现"，没有一轮问过"这个 spec 在数学上成立吗"。
结果：旁路（FOV、判分口径、门禁）修得越来越精致，主干方向是错的。

**因此以下四条是硬性要求，违反即视为流程失败：**

1. **规划阶段必做"范式审计"**（Leader 亲自做，结论写进 planbook，不许口述）：
   - 列出方案沿用的**每一条隐含前提**（共视区、光轴平行、基线方向、标定板需同时可见、平面板假设、
     目标静止、像素尺度一致……），逐条回答"在新条件下还成立吗"；
   - 对不成立的前提，必须写清**换成什么方法**，或**为什么暂时不换**（附代价）；
   - **未做范式审计不得派发"改造类"任务**。

2. **Critic 必须回答三问**，缺一问即 `BLOCKED`：
   - **Q1 原理**：这个方法在数学/物理上成立吗？前提是什么？能引就引 API 文档的显式约束
     （例：`stereoRectify` 假定光轴近平行；`stereoCalibrate` 需要同一标定物同时出现在两路）。
   - **Q2 范式**：它是否沿用了当前条件下已失效的旧范式？沿用了就判 **FAIL**，不要"Yes, but…"。
   - **Q3 证伪**：有没有**能证伪的数值实验**？即：构造带真值的合成装置，证明"错误方法会给出好看但无意义的数字"。
     没有这类实验的 PASS **一律无效**（先例：90° 合成实验里，旧 parallel 口径把 3 px 误差报成 0.243 px）。

3. **spec 与原理冲突 → 判 FAIL**。Critic 不得以"我只是按 spec 验收"放行，
   并应在报告中直接写"建议 Leader 重新设计该步"。

4. **原理不成立时优先"拒绝出数 + 说明所需条件"**，不许硬跑出一个数。
   **静默的错数比明确的失败贵得多**。

> 派发模板相应补充：Executor 卡片必须含"本方案的前提清单"；Critic 卡片必须含 Q1–Q3 三项。


---


### 11.8 收尾必须清理自己起的进程（硬条款，2026-11-29 用户当面指出）

> 用户原话：「最近几次，你提交任务之后都没有中断进程，这很不应该。」

**规则**：任何一次回答在结束前，凡是**由我启动的**东西，都要确认已经停掉。
"提交任务"不等于"收工"——留着一堆后台进程比不做还糟：它们占着相机、
占着端口、让下一次启动撞会话，而且用户根本不知道这些东西是哪来的。

**必须清理的**（都属于"我起的"）：

| 类型 | 例 |
| --- | --- |
| 后台 shell 任务 | `run_in_background=true` 的 run_tests / npm / 长探测 |
| GUI 实例 | 为验证图标/预览而起的 `run.bat guiw`、`SphereMotion.exe`、Tk 窗口 |
| Electron | `run.bat electron`、`electron.exe`、`preview_host.py` |
| 探针脚本 | scratchpad 里的 `probe_*.py` 起的进程、`child_*.py` 窗口 |
| 一次性服务 | 预览宿主、临时 HTTP 服务 |

**清理要按进程树**，不是只杀父进程 —— 只杀 cmd 会留下 `pythonw` / `conhost`
孤儿（本轮实测：5 个 `cmd /c run.bat electron` 各带一个 `conhost`）。

**判据（每次收尾都跑一遍）**：

```powershell
Get-CimInstance Win32_Process |
  Where-Object { $_.CommandLine -and (
      $_.CommandLine -match 'run\.bat' -or
      $_.CommandLine -match 'Three-dimensional-sphere' -or
      $_.CommandLine -match 'preview_host' -or
      $_.CommandLine -match '<本次用过的临时脚本名>') } |
  Select-Object ProcessId, Name, CommandLine
```

返回空（或只剩这条查询自己）才算干净。**不许说"应该没有了吧"** —— 要看输出。

**为什么写进宪法而不是记在心里**：这条已经连续犯了三次（图标验证、Electron
提权验证、任务栏图标验证），每次都是"跑完就写总结、忘了还有进程在跑"。
惯性错误只能靠固定动作拦。

**与"别杀用户进程"的边界**：只杀命令行里**能识别为本项目 / 我的临时脚本**的进程。
用户自己开的 `cmd /k`、VS Code 扩展的终端、别的程序一律不碰 ——
误杀别人的东西比留个孤儿进程更严重。


**启动器 `electron-skip-uac` 必须认第一个参数（2026-11-29，逃生门形同虚设）**：

用户按提示敲的是**单参数** `run.bat electron-skip-uac`，走到 `:do_electron` 时
`%~1` 就是它、`%~2` 是空。旧实现只判 `%~2`，于是**仍然弹 UAC** ——
文档与代码自相矛盾，而判据只 grep 字符串（"electron-skip-uac" 在文件里存在），
抓不到。现在三个位置都认：

```
if /i "%~1"=="electron-skip-uac" set "SM_NO_ELEVATE=1"
if /i "%~2"=="electron-elevated" set "SM_NO_ELEVATE=1"   rem Start-Process 追加的标记
if /i "%~2"=="electron-skip-uac" set "SM_NO_ELEVATE=1"   rem 旧两参数写法
```

同一条分支还改了退出码：**UAC 取消返回 3**（以前 `exit /b 0`），
否则 Tk 门厅已先显示"已启动"、用户以为起来了其实什么都没有。
判据：`selftest_ci_gate._elevation_checks()` 断言 `%~1` 与 `%~2` 两个位置都在。

**`launcher.exe` 的主路径必须注 `SPHERE_LAUNCHED_BY`（2026-11-29）**：

`launchRunBat()` 是双击 exe 走的**主路径**，但它是唯一没注这个环境变量的地方
（`batCommand()` / `markLauncher()` 都注了）。后果：`outputs/logs/launch.log`
与相机失败诊断里的 `entry=` 全记成 `direct`，而那正是这套日志存在的理由。
**判据**：`main.go` 的 `launchRunBat` 里必须有 `SPHERE_LAUNCHED_BY=launcher`。

**`findGuiScript` 不许再 glob 兜底（2026-11-29）**：

旧实现找不到 `apps/gui_main.py` 时会扫 `apps/*.py` 取**第一个含 "tkinter" 的**，
那可能是 `help_window.py` / `cameras_dialog.py` —— 程序"启动了"，但起来的是
孤儿组件，用户看到空窗口而日志一切正常。宁可报"找不到图形界面脚本"，
也不要**静默起错程序**。只认精确路径。

**Electron 的 GenTL 行：绑定传 `serial:`，预览传 `gentl:`（2026-11-29）**：

两个前缀**刻意不同**，别"顺手统一"：

| 用途 | 值 | 认它的地方 |
| --- | --- | --- |
| 绑定角色 | `serial:DB0448677` | `cameras.py pin` 的 `_split_serial()` |
| 预览身份 | `gentl:DB0448677` | `preview_host.py` 的 `_gentl_target_for()` |

曾经两者都写 `gentl:<serial>`，于是三个「绑定」按钮**永远失败**
（"没有匹配 gentl:… 的相机"），界面还看不出是参数格式错。
另：预览下拉的查找必须**同时**搜 PnP 与 `gentl.devices`，
否则选中工业相机后 `device === undefined` → 静默 return，点了没反应。
判据：`selftest_electron_gentl_render.js`。

**Electron 的开发者模式必须真的 gate 诊断（2026-11-29）**：

`loadDiagnostics()` 曾经在 `enterWorkspace()` 里**无条件**跑，而那条命令在主进程
是 **120 秒**超时的 `check_standards` + `i18n_guard`。用户模式把结果藏起来 =
白跑一次长任务 + 占 CPU，还与 Tk 主线（用户模式不跑自检）不一致。
现在走 `maybeLoadDiagnostics()`：只有 `developer` 才拉；切到开发者模式时补拉一次。
**判据**：`selftest_electron_gentl_render.js` 场景 6。

**安装包 payload 必须有 `assets/icons/`（2026-11-29，图标问题第三次复发）**：

`[Icons]` 三处 + `UninstallDisplayIcon` 都引用 `{app}\assets\icons\app.ico`，
但 `make_clean_bundle` 的 `EXTRA_GLOBS` 漏了这个 glob → 装完快捷方式是白纸/羽毛，
**而构建脚本一路成功**。三条一起守：

1. `make_clean_bundle.EXTRA_GLOBS` 含 `assets/icons/*.ico` / `*.png`；
2. `installer/verify_payload.py` 的 `REQUIRED` 含这两个文件；
3. **`build_installer.bat` 在 ISCC 之前调 `verify_payload.py`**，失败就中止
   （以前只在文档里写"请手跑"，脚本从不调用）。

判据：`selftest_installer_runtime.py` 直接读**产物 zip**，断言里面真的有
合法的 `app.ico`（头部 `00 00 01 00`、>1 帧）—— 只读白名单字符串是不够的，
字符串对了而打包时没进去同样会白屏。

**`python_env.txt` 升级时不许被无条件重写（2026-11-29）**：

`CurStepChanged(ssPostInstall)` 每次都重写指针，默认选项是 bundled →
用户上次选的 conda/外部解释器在**升级后被静默改回自带**。
现在用 `InterpTouched` 标志：向导里用户没主动改过解释器页、且磁盘上已有指针，
就保留原值。注意 Inno 6 的 `TInputOptionWizardPage` **没有** `OnClick`，
只能用 `CurPageChanged`（预选旧值）+ `NextButtonClick`（比较是否变了）两条官方事件凑。
同一条 `[Files]`（runtime）加了 `uninsneveruninstall`：否则 Inno 会删掉自己装过的
全部文件，卸载页的「删除内嵌运行时」勾不勾都一样。

**多端一致性：实时落盘的 `seeds.json` 必须带 `ball_kind`（2026-11-29）**：

离线入口 `run_stereo_video._pick_detector()` 按 `seeds.json` 的 `ball_kind` 决定
用哪个检测器；**空值被当作旧文件、改判 `specular`**。实时以前不写这个字段 →
"实时跑出来的会话，再离线重跑"用的是**另一个检测器**，同一段轨迹必然不同，
两边还都不报错。

写入值必须是 `ball_kind` 的**合法值**（`metal` / `plastic`），不是检测器名：
实时允许 `color`/`motion`，直接写进去会让离线打"`ball_kind='color'` 不认识"。
映射：`color`→`plastic`、`motion`→`plastic`（都不靠镜面反射）。
判据：`tests/selftest_multi_entry.py`（含反向自证：不写 kind 时离线确实会改判）。

## 附：`.bat` 正文的两条硬约定（踩过，别再来一次）

1. **UTF-8 无 BOM + 开头 `chcp 65001`**：`cmd.exe` 按当前代码页解析 .bat 正文，
   不切码页中文提示会变乱码。
2. **行尾必须 CRLF**：LF-only 的 .bat 只要正文含多字节字符，cmd 的行同步就会错乱 ——
   一行被从中间劈开、`rem` 的尾巴被当命令执行，报一堆看不懂的
   `'re' 不是内部或外部命令`。**看着像编码问题，其实是行尾问题。**

改完 `run.bat` **必须复跑一次**（`run.bat check`，几秒）。
