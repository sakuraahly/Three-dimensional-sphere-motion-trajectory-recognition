"""GUI 文案的**人工种子词典**：中文片段/整句 → 英文。

这是少量**固定词条的精确译文**。完整界面句子在 `apps/i18n_data.py` 中维护；
运行时**不做**逐词/子串替换 —— 那样的输出会把中文和英文拼成
`Record与识别`、`Calibration堆栈`，比保留中文更难读。

新增界面文案由 `apps/tools/i18n_extract.py --write` 登记，再补完整英文句子；
本词典只用于确实稳定的短词条（确定 / 取消 / 保存等）。

约定（改词典前先读）：
- key 必须是**界面上真实出现**的中文片段，不要写整篇译文式的长句；
- 单字 key 尽量少放（"左"/"右" 这类容易在别处误伤），优先放双字以上；
- 带前后空格的片段（如 " 个任务"）是为了拼接句，保留空格；
- value 里不要再出现中文，否则运行时判断"是否译完"会失灵；
- 专有名词保持项目口径：装置=Rig、会话=Session、标定=Calibration。

代码注释、日志格式串、变量名、文件路径**不在这里**，也不应该进来。
"""

from __future__ import annotations

SEED: dict[str, str] = {
    "中轴采集：拍摄": "Device90 capture: take photo",
    "中轴采集：确认后移": "Device90 capture: confirm move",
    "中轴采集：重拍": "Device90 capture: retake photo",
    "中轴采集：结束本段": "Device90 capture: end stage",
    "中轴采集：开始 B 段": "Device90 capture: start stage B",
    "中轴采集：新建序列": "Device90 capture: new sequence",
    "中轴采集预览：{camera}": "Device90 preview: {camera}",
    "相机帧为空或格式非法，无法保存": "Camera frame is empty or invalid; cannot save",
    "同一段站位图像分辨率不一致：已拍 {old_w}x{old_h}，当前 {new_w}x{new_h}；请重开采集序列":
        "Resolution mismatch within the same stage: captured {old_w}x{old_h}, current {new_w}x{new_h}; start a new capture sequence",
    "A/B 两段图像分辨率不一致：另一段 {other_w}x{other_h}，当前 {new_w}x{new_h}；请使用与另一段相同的采集分辨率":
        "Stage A/B resolution mismatch: the other stage is {other_w}x{other_h}, current is {new_w}x{new_h}; use the same capture resolution for both stages",
    "会话记录不是 JSON 对象": "Session record is not a JSON object",
    "检查中轴 90° 标定图（左 A 板 / 右 B 板检出质量与站位配对）…":
        "Checking edge-90 calibration images (left board A / right board B detection and station pairing)...",
    # ---- 通用动作 / 按钮 ----
    "确定": "OK", "取消": "Cancel", "确认": "Confirm", "保存": "Save",
    "删除": "Delete", "刷新": "Refresh", "关闭": "Close", "退出": "Exit",
    "全屏": "Fullscreen", "搜索": "Search", "开始": "Start", "停止": "Stop",
    "暂停": "Pause", "继续": "Continue", "重试": "Retry", "选择": "Select",
    "选择…": "Browse…", "打开": "Open", "导出": "Export", "导入": "Import",
    "新建": "New", "编辑": "Edit", "编辑…": "Edit…", "添加": "Add",
    "移除": "Remove", "已移除": "Removed", "保留": "Keep", "清理": "Clean up",
    "全选": "Select all", "返回": "Back", "下一步": "Next", "完成": "Done",
    "已完成": "Completed", "应用": "Apply", "重置": "Reset", "复制": "Copy",
    "查看": "View", "帮助": "Help", "关于": "About", "设置": "Settings",
    "管理": "Manage", "运行": "Run", "执行": "Run", "中断": "Abort",
    "跳过": "Skip", "进入": "Open", "工具": "Tools", "工具条": "Toolbar",
    "选到此处": "Select up to here", "按时间选择": "Select by time",
    "用基线算夹角": "Angle from baseline", "重新读取标定": "Reload calibration",
    "是": "Yes", "否": "No", "有": "Yes", "无": "No", "全部": "All",
    "未选择": "Nothing selected", "不使用": "None", "左右": "left/right",

    # ---- 状态 / 结果 ----
    "就绪": "Ready", "运行中": "Running", "检查中…": "Checking…",
    "通过": "Pass", "不通过": "Fail", "失败": "Failed", "警告": "Warning",
    "错误": "Error", "已保存": "Saved", "不存在": "Missing",
    "不匹配": "Mismatch", "匹配": "Match", "未记录": "Not recorded",
    "未知名": "Unknown", "参数不对": "Invalid parameters",
    "先选一个任务": "Select a task first",
    "先选一个装置档案": "Select a rig profile first",
    # ---- 实时三维任务结束回写（卡 4） ----
    "实时三维已被中断，没有正常结束；需要时重新打开相机再试":
        "Realtime 3D was interrupted before finishing; reopen the cameras and "
        "try again if needed",
    "实时三维已结束（相机已释放）":
        "Realtime 3D ended (cameras released)",
    "实时三维没能打开相机（退出码 {code}）：先关闭占用相机的其它程序，"
    "再点「相机管理」确认两台都能出画面；详情看任务日志":
        "Realtime 3D could not open the camera (exit code {code}): close other "
        "programs using the camera, then open Camera management to confirm both "
        "cameras produce frames; see the task log for details",
    "实时三维异常结束：相机掉线或被其它程序占用（退出码 {code}）："
    "先关闭占用相机的程序，再点「相机管理」确认两台能出画面；详情看任务日志":
        "Realtime 3D ended abnormally: camera disconnected or held by another "
        "program (exit code {code}): close programs using the camera, then open "
        "Camera management to confirm both cameras produce frames; see the task "
        "log for details",
    "实时三维没能启动：标定与当前相机分辨率不匹配（退出码 {code}）："
    "按标定档重开相机或重新标定；详情看任务日志":
        "Realtime 3D could not start: calibration does not match the current "
        "camera resolution (exit code {code}): reopen the cameras at the "
        "calibration resolution or recalibrate; see the task log for details",
    "实时三维未正常完成（退出码 {code}）：查看任务日志了解原因；"
    "若怀疑相机问题，打开相机管理确认设备能出画面":
        "Realtime 3D did not finish normally (exit code {code}): check the task "
        "log for the reason; if you suspect a camera problem, open Camera "
        "management to confirm the devices produce frames",
    "[失败] ": "[Failed] ", "[错误] ": "[Error] ",
    "[警告] ": "[Warning] ", "[跳过] ": "[Skipped] ",
    "[任务 ": "[Task ", "任务 ": "Task ", " 个任务": " tasks",
    " 个文件 / ": " files / ", " 个": " ", " 张": " images",
    " 帧": " frames", "共 ": "Total ", "已选 ": "Selected ",
    "已确认停掉 ": "Stopped ", "读不了 ": "Cannot read ",
    "打不开 ": "Cannot open ", "（返回码 ": "(exit code ",
    "（读不到：": "(unreadable: ", "，耗时 ": ", elapsed ",
    "，实际 ": ", actual ", "，基线 ": ", baseline ",
    "本次日志：": "Log: ", "下一步：": "Next: ",
    "，缺 ": ", missing ", "缺 ": "Missing ",

    # ---- 相机 / 标定 ----
    "相机": "Camera", "相机设备": "Camera devices",
    "相机设备管理": "Camera devices", "相机设置": "Camera setup",
    "相机检查": "Camera check", "左目": "Left camera", "右目": "Right camera",
    "Harvester/GenTL 相机会自动使用自身最高分辨率/帧率，不需要「实际模式」再选档":
        "Harvester/GenTL cameras use their maximum resolution and frame rate automatically; "
        "no need to pick a mode with Actual mode.",
    "Harvester/GenTL 相机按 serial 绑定，不使用 capture_index；请直接点「设为左 / 设为右」。":
        "Harvester/GenTL cameras are bound by serial and do not use capture_index; "
        "use Set as left/right directly.",
    # 2026-11-25 补：这些状态句只在按钮触发后才出现，静态门禁扫不到。
    "左右是 auto：先固定成角色名或实测采集编号，「实际模式」不能替 auto 猜是哪台":
        "Both sides are set to auto: bind them to role names or verified capture "
        "indices first. Actual mode cannot guess the camera for auto.",
    "「{value}」不是角色名也不是采集编号：port:/id:/name: 先用「换相机…」pin 成 left/right；实际模式只认角色或实测编号":
        '"{value}" is neither a role name nor a capture index: for port:/id:/name: '
        "values, use Change camera… to pin it as left/right first. Actual mode "
        "accepts only roles or verified indices.",
    "正在连接（Harvester/GenTL）…": "Connecting (Harvester/GenTL)…",
    "已连接，等第一帧…": "Connected, waiting for the first frame…",
    "正在读取相机能力并连接…": "Reading camera capabilities and connecting…",
    "还没拿到实时画面，不能确认采集索引；等画面出来后再点":
        "No live frame yet, so the capture index cannot be confirmed. "
        "Try again after a frame appears.",

    # 2026-11-26 i18n_guard 门禁抓到：这些界面写入点以前没进词典。
    "旧实例没有窗口": "Old instance has no window",
    # 2026-12-02「普通权限的旧实例挡住管理员启动」：用户报"用管理员身份启动
    # 根本打不开"。锁不区分权限，所以必须把这件事说出来并给出口。
    "旧实例权限更低": "Old instance runs with lower privileges",
    "已经有一个「普通权限」的实例在运行（PID {pid}）。\n\n"
    "本次是用管理员权限启动的，但单实例锁不分权限，"
    "所以它把这次启动挡住了 —— 现在窗口里那个仍是普通权限。\n\n"
    "结束它并用管理员权限重新启动吗？（会中断旧窗口里的任务）":
        "An instance with normal privileges is already running (PID {pid}).\n\n"
        "This launch requested administrator rights, but the single-instance "
        "lock ignores privilege level, so that instance blocked it. "
        "The window you see is still the normal-privilege one.\n\n"
        "End it and restart with administrator rights? "
        "(Tasks in the old window will be interrupted.)",
    "⚠ 代码在 {stamp} 更新过（{n} 个文件），"
    "本窗口跑的还是旧的 —— 关掉程序重开才会生效":
        "⚠ Code was updated at {stamp} ({n} file(s)); "
        "this window is still running the old version. "
        "Close the program and reopen it for the changes to take effect.",
    "检测到旧实例 PID {pid} 正在运行，但没有可见窗口。\n\n"
    "它可能还占着相机，导致新窗口打不开。\n"
    "结束旧实例并重新启动吗？（会中断旧窗口里的任务）":
        "An old instance (PID {pid}) is running but has no visible window.\n\n"
        "It may still hold the camera, which prevents the new window from "
        "opening.\nEnd the old instance and restart? (Tasks in the old window "
        "will be interrupted.)",
    "；这段会话没有点选球心，球种类已复位为纯色塑料球":
        "; no ball center was picked in this session; the ball kind was reset "
        "to the solid plastic ball preset",
    "（没找到录制器写的元数据，实测分辨率/帧数暂时未知）":
        "(recorder metadata not found; measured resolution/frame rate unknown "
        "for now)",
    "\n\n现在开着的、可能占着相机的程序：{hogs}":
        "\n\nPrograms currently running that may be using the camera: {hogs}",
    "排队等前一路打开（最多 3 秒）…":
        "Waiting for the previous camera to finish opening (up to 3 s)…",
    "前一路还没开完，先并行试一次…":
        "Previous camera is still opening; trying both in parallel once…",
    "左": "Left", "右": "Right", "双目": "Stereo", "单目": "Monocular",
    "平行": "Parallel", "大角度": "Angled", "装置": "Rig",
    "装置档案": "Rig profiles", "当前装置：": "Active rig: ",
    "装置：": "Rig: ", "标定": "Calibration", "标定前置检查": "Calibration precheck",
    "双目标定": "Stereo calibration", "标定复检": "Calibration recheck",
    "内参：": "Intrinsics: ", "内参": "Intrinsics", "外参": "Extrinsics",
    "基线": "Baseline", "视差": "Disparity", "焦距": "Focal length",
    "棋盘": "Checkerboard", "内角点·列": "Inner corners · cols",
    "内角点·行": "Inner corners · rows", "方格边长 mm": "Square size (mm)",
    "目标对数": "Target pairs", "最少对数": "Min pairs",
    "停稳上限 px": "Stable threshold (px)", "帧率": "Frame rate",
    "分辨率": "Resolution", "曝光": "Exposure", "画质诊断": "Quality diagnostics",
    "[链式标定] ": "[Chained calibration] ",

    # ---- 会话 / 数据 / 检测 ----
    "会话": "Session", "当前会话 ": "Current session ",
    "会话目录": "Session folder", "历史会话": "Session history",
    "数据管理": "Data manager", "数据管理 · 脱敏导出": "Data manager · anonymized export",
    "操作说明": "Help", "3D 查看器": "3D viewer",
    "打开 3D 查看器": "Open 3D viewer", "垃圾清理": "Junk cleanup",
    "移到回收站": "Move to Recycle Bin", "回收站": "Recycle Bin",
    "任务管理器和运行日志": "Tasks & logs", "任务": "Task",
    "运行日志": "Run log", "状态": "Status", "模式": "Mode",
    "检测方法": "Detector", "颜色预设": "Color preset",
    "点选球心": "Pick ball center", "球心已保存：": "Ball center saved: ",
    "球直径(米)": "Ball diameter (m)", "预测视野(秒)": "Prediction horizon (s)",
    "帧": " frames", "半径": "Radius", "球": "Ball",
    "三维": "3D", "坐标": "Coordinates", "轨迹": "Trajectory",
    "可视化 JSON：": "Visualization JSON: ", "3D + 视频": "3D + video",
    "导出 JSON": "Export JSON", "导出标准数据 ": "Export standard data ",
    "校验数据 ": "Validate data ", "校验数据": "Validate data",
    "① 校验数据": "1. Validate data", "② 点选球心": "2. Pick ball center",
    "跑离线三维": "Run offline 3D", "录制双目": "Record stereo",
    "录制": "Record", "实时摄像头检测": "Live camera detection",
    "离线视频分析": "Offline video analysis", "实时检测": "Live detection",
    "开始识别": "Start detection", "开始实时识别": "Start live detection",
    "双目工作台": "Stereo workbench",
    "回归测试": "Regression tests", "规范自查": "Standards check",
    "一键启动": "One-click launch",

    # ---- 门厅 / 帮助 ----
    "球形物体三维运动轨迹识别": "3D Sphere Motion Trajectory Recognition",
    "单目 · 一台相机": "Monocular · one camera",
    "平行双目 · 两路光轴近平行": "Parallel stereo · nearly parallel axes",
    "大角度双目 · 接近直角": "Angled stereo · near right angle",
    "快速上手": "Quick start",
    "三步走：选装置 → 标定 → 录制": "Three steps: rig → calibration → recording",
    "先选装置类型，再按窗口里的三步走；参数只在用到它的那一步出现":
        "Pick a rig first, then follow the three steps; parameters appear only where needed.",
    "（窗口内「数据源」可换任意会话）": "(Use Data Source in the window to switch sessions)",
    "按回车返回主菜单…": "Press Enter to return to the main menu…",
    "按回车继续…": "Press Enter to continue…",
    "输入编号并回车 > ": "Enter a number and press Enter > ",
    "按回车返回": "Press Enter to return",

    # ---- 操作说明：分区与条目标题（窗口里最显眼的文字） ----
    "主界面": "Main window", "常见问题": "FAQ",
    "先搞清楚坐标系：X 右 / Y 下 / Z 前":
        "Coordinate system: X right / Y down / Z forward",
    "三种装置怎么选": "Which rig should I use",
    "门厅三张卡在说什么": "What the three cards mean",
    "工具条各按钮": "Toolbar buttons",
    "装置档案里的「采集档」为什么必须填":
        "Why capture settings are required in a rig profile",
    "录制前会体检什么": "Pre-recording checks",
    "两路相机同时打开失败": "When two cameras cannot open together",
    "录多长、帧率多少": "Clip length and frame rate",
    "标定板参数怎么填": "Checkerboard parameters",
    "joint（两路共视）和链式（单板）怎么选":
        "Joint vs. chained calibration",
    "拍标定图的要领": "Tips for capturing calibration images",
    "鼠标怎么用": "Mouse controls",
    "视角预设：为什么左视右视横轴是 Z":
        "View presets: why Z is the horizontal axis",
    "「最佳视角」按钮做了什么": "What Best view does",
    "曲线上的小圆点是采样点": "Dots on the curve are real samples",
    "左上角「坐标极值」和分度值": "Coordinate extremes and axis steps",
    "播放器：逐帧步进": "Player: frame stepping",
    "视频面板：两格时间和帧号": "Video panel: two timestamps and frame number",
    "状态符号什么意思": "Status icons explained",
    "怎么选一段区间": "Selecting a time range",
    "导出类别怎么勾": "Choosing export categories",
    "曲线跑到框外 / 背景不跟着动":
        "Curve leaves the box / background does not follow",
    "图太小、四周留白很多": "Plot too small with large margins",
    "点「3D 查看器」打开的却是旧会话": "3D viewer opens an old session",
    "标定做完了但录制说尺寸不对":
        "Calibration done but recording reports wrong size",
    "单目和双目的 Z 能直接比吗":
        "Can monocular and stereo Z be compared directly",
    "还不能用：": "Not ready: ", "正在打开 3D 查看器：": "Opening 3D viewer: ",
    "已运行": "Finished", "当前会话": "Current session",

    # ---- 2026-11-07：补「标定与训练工具」用得上的常用词 ----
    # 加这些不是为了那一个对话框，是因为它们**到处都在用**（输入框标签、
    # 按钮、状态条），而词典里一条都没有 —— 英文模式下这些词会原样留中文，
    # 拼出来的句子就变成 "Start训练" 这种中英混排。
    # 注意：自动组词是"按 key 长度降序做短语替换"，短词先放会被长词截走，
    # 所以这里一律放**双字以上的名词/动词**，不加单字。
    "输出": "Output", "目录": "Directory", "设备": "Device",
    "训练": "Train", "数据集": "Dataset", "标定板": "Calibration board",
    "浏览": "Browse", "生成": "Generate", "计算": "Compute",
    "格式": "Format", "备注": "Note", "纸张": "Paper",
    "图片": "Image", "轮数": "Epochs", "尺寸": "Size", "批": "Batch",
    "验证集": "Validation set", "标注": "Annotation",
    # 整词优先于逐字拼：这几条在按钮上反复出现，拼错了很显眼
    "开始训练": "Start training", "生成标定板": "Generate board",
    "打开取色窗口": "Open color picker", "导出数据集": "Export dataset",
    "计算并保存": "Compute and save", "只算不写": "Dry run",
    "只统计不写文件": "Count only, write nothing",
    # 工业相机（GenTL）状态条：这三句是 2026-12-02 给 `camera_role_text` 加的，
    # 用 `tf` 的占位符模板写法（`序列号 {s}`），英文不能靠逐词拼。
    "GenTL 工业相机": "GenTL industrial camera",
    "序列号 {s}": "serial {s}",
    "序列号为空的配置无效": "empty serial makes this config invalid",
    # 采集档：GenTL 不套 UVC 的 1920×1080 安全档（双路 MSMF 会失效那一档），
    # 而是让相机按自身最高档开（2026-12-02）。
    "GenTL 相机原生最高档": "GenTL camera native maximum resolution",
    # 整句标签：自动组词是"逐词替换、不加空格"，所以「输出目录」会拼成
    # OutputDirectory、「验证集会话数」会拼成 Validation setSession数。
    # 界面上真实出现的**标签整句**必须单独登记，拼出来的英文才读得通。
    "输出目录": "Output directory", "标定目录": "Calibration directory",
    "数据集目录": "Dataset directory", "保存到": "Save to",
    "棋盘（内角点）": "Checkerboard (inner corners)",
    "地面棋盘图": "Ground checkerboard image",
    "从图片取色": "Pick color from image", "或从相机取": "Or from camera",
    "只导这一段": "Only this session",
    "验证集会话数": "Validation sessions",
    "训练参数": "Training parameters", "列数": "Columns", "行数": "Rows",
    "边长 mm": "Square size mm", "批大小": "Batch size",
    # ---- 2026-11-07 傍晚之后：分区可拖动 / 错误摘要 ----
    "相机预览详细原因": "Camera preview error details",
    # ---- 2026-11-08：界面回调异常留痕（pythonw 没有 stderr）----
    "界面出过一次错（已自动恢复）：详情见 outputs/logs/gui_errors.log":
        "The interface hit an error (recovered automatically): "
        "see outputs/logs/gui_errors.log",
    "重试这一路": "Retry this camera",
    "用 DSHOW 试开": "Try again with DSHOW",
    # ---- 2026-11-07 傍晚之后：多路预览 ----
    "预览（可同时开多路）": "Preview (multiple cameras at once)",
    "预览全部外接": "Preview all external",
    "停止全部预览": "Stop all previews", "停止预览": "Stop preview",
    "正在打开…": "Opening…", "等待画面…": "Waiting for frames…",
    "预览中": "Live",
    "按画面认清哪台是左/右，然后选中它点「设为左 / 设为右」。预览可以同时开多路，用来并排比对；绑定按设备身份记，换 USB 口也不会漂。":
        "Identify left/right by the picture, then select a device and click Set as left / Set as right. "
        "Previews can run side by side for several cameras at once. Roles are bound to device identity, "
        "so swapping USB ports will not shift them.",
    "这台还没出画面：慢相机可能要 20–30 秒；若一直不出，检查是否被别的程序占着，或拔插一次":
        "No frame yet: a slow camera can take 20-30 seconds. If it stays blank, check whether another "
        "app is using it, or unplug and plug it back in.",
    # ---- 2026-11-07 傍晚：GUI 内相机管理对话框的短标签 ----
    "相机管理": "Camera Manager", "设备": "Device",
    "USB 端口": "USB port", "当前角色": "Current role",
    "预览这台": "Preview this", "设为左": "Set as left",
    "设为右": "Set as right", "设为主相机": "Set as main",
    "标为无关": "Mark unused", "取消无关": "Unmark",
    "刷新列表": "Refresh list", "关闭": "Close",
    "没有预览": "No preview", "读取设备中…": "Reading devices…",
    "正在打开画面…": "Opening preview…",
    "预览（选中一台后点「预览这台」）":
        "Preview (select a device, then click Preview this)",
    "（收够就停；板摆稳、清晰就自动收）":
        "(Stops when enough pairs are collected; sharp, steady board shots are saved automatically)",
    # ---- 2026-11-07 下午：平行窗恢复「目标对数」----
    # 逐词拼会读成 "Target对数 张" 这种混排，整句登记才说得通。
    # 注意：这一轮一度写过「五个角都要拍到，5/5 全绿」，用户明确要求去掉
    # 这个限制，那句与它的译文都已删除 —— 别再往种子词典里放回来。
    "目标对数 张": "Target pairs",
    # ---- 2026-11-07：工具台六张卡的**说明长句** ----
    # 为什么这些也进种子：自动组词是"逐词替换"，一段 60 字的中文说明会被拼成
    # 几十个英文单词硬凑成的一句话 —— 每个词各自对，整句读不懂。说明文字是
    # 用户第一次打开工具台时唯一能读到的东西，宁可人工写三句。
    # （其余三张卡的说明全由上面的常用词拼得出，已经读过，不再单列。）
    ("第一次用、或者手里那块板是别人给的，先在这里生成一份。"
     "打印时必须选「实际大小 / 100%」，不要选「适应页面」——"
     "打完拿尺子量方格边长，量出来是多少，标定时「方格边长」就填多少。"):
        "First time here, or the board in your hand came from someone else: "
        "generate one here. When printing you must pick \"Actual size / 100%\", "
        "never \"Fit to page\" — then measure the square edge with a ruler and "
        "enter that measured value as the square size when calibrating.",
    # 2026-11-20：这句改过一次 —— 原文写的是"让 Y 轴真的指向「上」"，与实现不符
    # （世界系的 Z 才是棋盘/地面法向；`-z` 时 Z 朝上、Y 反而朝上）。中英文一起换掉。
    ("三维轨迹默认落在相机系，只能看形状；要让 Z 轴指向地面法向"
     "（朝上还是朝下由下面的下拉框决定），就得拍一张棋盘平放在地面的左相机图，"
     "在这里算一次 T_world_cam。这是一次性离线标定：拍一张、算一次、落盘，"
     "运行期只读 config/world_frame.json。"
     "注意：Z 朝上（-z）时 Y 会同时反向，这是保持右手系的代价。"):
        "By default the 3D track lives in the camera frame, so only its shape "
        "is meaningful. To make +Z follow the ground normal (up or down is "
        "chosen by the drop-down below), take one left-camera photo with the "
        "checkerboard lying flat on the ground and compute T_world_cam here. "
        "This is a one-off offline calibration: shoot once, compute once, "
        "save it; at run time only config/world_frame.json is read. Note: "
        "choosing Z up (-z) flips Y as well — that is the price of keeping "
        "the frame right-handed.",
    ("镜面金属球、花色水果这类「经典方法全灭」的目标，最后一步是让它学球长什么样。"
     "数据来自上面⑤导出的数据集。验收不看 mAP，看圆心误差 —— "
     "检测结果只是种子，后面跟踪、测深、预测全从它出发，"
     "圆心错 10 px 半径再准也没用。"
     "CPU 上很慢（几十轮可能几小时），有独显就把设备填 cuda:0。"):
        "For specular metal balls, patterned fruit and other targets where all "
        "classic methods fail, the last resort is to let a model learn what "
        "the ball looks like. The data comes from the dataset exported in "
        "step 5 above. Acceptance is not mAP but centre error: the detection "
        "is only a seed for tracking, depth and prediction, so a 10 px centre "
        "error makes even an accurate radius worthless. CPU is very slow "
        "(dozens of epochs may take hours); with a discrete GPU set device to "
        "cuda:0.",

    # ---- 相机管理窗口：预览失败结论 + 动态状态句（2026-11-24）----
    # 这些都是"整句模板"（含 {name}/{path}/{n} 等占位符），运行时由
    # i18n.tf() 先翻模板再填数据。数据（设备名/路径/数值）绝不翻译。
    "采集会话失效（不是相机坏）：先把这台 USB 拔插一次，再点「重试这一路」":
        "Capture session invalidated (the camera is not broken): unplug and "
        "replug this USB device once, then click Retry this feed",
    "打不开：先等 30–60 秒再点「重试这一路」（上一路刚用过要放手）；再查占用（Windows 相机 / QQ）；还不行拔插这台":
        "Cannot open: wait 30–60 s, then click Retry this feed (the previous "
        "feed needs time to release); check for conflicts (Windows Camera / "
        "QQ); if still stuck, replug this camera",
    "打开了但没画面：先拔插这台，再查镜头遮挡/占用":
        "Open but no image: replug this camera first, then check lens "
        "covering / conflicts",
    "为什么这里不切换后端：DSHOW 的编号与这份设备列表不是同一套，按同一个编号打开可能开到别的设备。所以预览只用系统默认后端（MSMF）。":
        "Why the backend is not switched here: DSHOW indices do not match "
        "this device list; opening the same number may reach a different "
        "camera. Preview therefore uses only the system default backend (MSMF).",
    "下一步：① 先点卡片上的「重试这一路」；② 还不行就拔插一次这台相机的 USB，并关掉可能占着相机的程序（微信 / QQ / 钉钉 / OBS / Windows 相机等）；③ 所有相机（含内置）都打不开，先查 设置 → 隐私和安全性 → 相机 → 允许桌面应用访问相机；④ 仍打不开就跑 run.bat doctor 或 python apps/tools/cameras.py doctor —— 它只报告，不改配置、也不绑左右角色。":
        "Next steps: 1) click Retry this feed on the card; 2) if that fails, "
        "replug this camera's USB and close apps that may hold it (WeChat / "
        "QQ / DingTalk / OBS / Windows Camera, etc.); 3) if no camera opens "
        "(including built-in), check Settings → Privacy & security → Camera "
        "→ allow desktop apps; 4) if still stuck run run.bat doctor or python "
        "apps/tools/cameras.py doctor - it only reports, changing no config "
        "and binding no roles.",
    "未实测": "Not measured",
    "\n\n现在开着的、可能占着相机的程序：{hogs}":
        "\n\nApps currently running that may hold the camera: {hogs}",
    "｜现在开着 {hogs}，可能占着相机": " | {hogs} is running and may hold the camera",
    "｜两台都这样＝系统的相机服务卡住了：重启电脑比拔插更彻底":
        " | both feeds like this = the system camera service is stuck: "
        "restarting the PC is more thorough than replugging",
    "（全文：{log}）": "(full text: {log})",
    "（双击状态行看全文）": "(double-click the status line for full text)",
    "相机 #{index}：{brief}{note}{tail}": "Camera #{index}: {brief}{note}{tail}",
    "{stage} 已等 {secs} 秒": "{stage}: waited {secs} s",
    "还没出画面：慢相机可能要 20–30 秒；一直不出就检查占用或拔插一次":
        "No image yet: a slow camera may need 20–30 s; if it never shows, "
        "check conflicts or replug once",
    "预览中": "Previewing",
    "画面显示不出来：{exc}": "Cannot display the image: {exc}",
    "#{index} 出图了；总共 {n} 路画面在同时跑":
        "#{index} is showing frames; {n} feeds running in total",
    "界面刷新出过错（{n} 次，已自动恢复；详情见 outputs/logs/camera_preview.log）":
        "UI refresh errored ({n} times, auto-recovered; see "
        "outputs/logs/camera_preview.log)",
    "⚠ 界面代码在 {stamp} 又改过（{n} 个文件），当前窗口还是旧版 —— **关掉程序重开**才会生效":
        "Warning: UI code changed again at {stamp} ({n} files); this window "
        "is still the old version - close and reopen the app to apply",
    "#{index} 已经在预览了；要重开先点卡片上的「重试这一路」":
        "#{index} is already previewing; to restart, click Retry this feed on the card",
    "#{index}「{name}」是虚拟摄像头，不参与绑定、也不在这里预览（它只注册在别的后端，PnP 列表里没有它）":
        "#{index} '{name}' is a virtual camera - not used for binding or "
        "preview here (it is only registered under another backend, absent "
        "from the PnP list)",
    "提示：#{index} 被当前相机规则标为内置/不推荐；要看外接相机请选择未标记的设备":
        "Note: #{index} is marked built-in/not recommended by the current "
        "camera rules; to see external cameras choose an unmarked device",
    "正在打开 #{index}（首帧最坏约 30 秒）。可以同时再开别的相机，彼此不打断。":
        "Opening #{index} (worst-case first frame about 30 s). You can open "
        "other cameras at the same time; they do not interrupt each other.",
    "已并行打开 {n} 路预览；每路互不干扰，慢的那路继续等首帧，不会拖住别的路":
        "Opened {n} previews in parallel; each is independent, the slow one "
        "keeps waiting for its first frame without holding up the others",
    "没保存：{exc}": "Not saved: {exc}",
    "门限没保存：{exc}": "Thresholds not saved: {exc}",
    "自动刷新：{n} 台｜{check}": "Auto-refresh: {n} cameras | {check}",
    "已自动清理离线/换口角色：{roles}｜{check}":
        "Auto-cleaned offline/moved roles: {roles} | {check}",
    "已清空位次漂移角色的采集索引（需重新 identify）：{caps}｜{check}":
        "Cleared capture index for position-drifted roles (re-run identify): "
        "{caps} | {check}",
    "已自动清理离线/换口角色：{roles}；已清空位次漂移角色的采集索引：{caps}｜{check}":
        "Auto-cleaned offline/moved roles: {roles}; cleared capture index for "
        "position-drifted roles: {caps} | {check}",
    "{role}={label} 一致{drift}": "{role}={label} matches{drift}",
    "{role}={label} 采集索引未实测{drift}":
        "{role}={label} capture index not measured{drift}",
    "{role}={label} 不在线/身份变了{drift}":
        "{role}={label} offline / identity changed{drift}",
    "{role}={label} 位次或端口漂移{drift}": "{role}={label} drifted{drift}",
    "其中 {bits}": " ({bits})",
    "名字 {old} → {new}": "name {old} -> {new}",
    "位次 {old} → {new}": "position {old} -> {new}",
    "端口变了": "port changed",
    "设备名字变了：{role} 原来是「{old}」，现在是「{new}」（身份没变，配置仍然有效）":
        "Device name changed: {role} was \"{old}\", now \"{new}\" "
        "(identity unchanged, the binding is still valid)",
    "已写入 {path}{extra}": "Written to {path}{extra}",
    "已写入 {path}。筛选门限从下一次自动挑相机/成对协商起生效":
        "Written to {path}. Filter thresholds take effect from the next "
        "auto camera selection / pair negotiation",
    "#{index}「{name}」是虚拟摄像头，不能设成 {role} —— 它不是物理设备（PnP 列表里没有它），请选一台真实的相机":
        "#{index} '{name}' is a virtual camera and cannot be set as {role} - "
        "it is not a physical device (absent from the PnP list); choose a "
        "real camera",

    # ---- 2026-11-24 第二轮截图反馈：Treeview 单元格 + hint() 工厂文案 ----
    "(没名字)": "(unnamed)",
    "内置": "Built-in",
    "无关": "Ignored",
    "虚拟(不绑定)": "Virtual (not bound)",
    "检查中…": "Checking…",
    "读取相机…": "Reading cameras…",
    "正在读取设备列表（只枚举，不开相机）…":
        "Reading device list (enumeration only, no camera opened)…",
    "已停止全部预览": "All previews stopped",
    "没找到外接相机（列表里只有内置/红外/虚拟，或已标无关）":
        "No external camera found (the list only has built-in/IR/virtual or "
        "marked-ignored devices)",
    "相机管理已经开着了：同一个程序只留一个，避免两处同时抢相机":
        "The camera manager is already open: only one per app, to avoid two "
        "windows competing for the same camera",
    "设备列表是空的：先点「刷新列表」":
        "The device list is empty: click Refresh list first",
    "设备列表是空的：先点「刷新列表」；还是空的就查 USB":
        "The device list is empty: click Refresh list first; if still empty "
        "check the USB connection",
    "「换目录…」平时不用动：只有会话根目录被移走、或录像改放到别的磁盘时，才用它把上面的列表指到新位置。它只改「以后再录的存哪」，不搬动已有会话，也不修复已经丢了的目录。":
        "Change folder… is normally untouched: only use it when the session "
        "root was moved or recordings now live on another disk, to point the "
        "list above to the new location. It only changes where future "
        "recordings go; it does not move existing sessions or repair missing "
        "directories.",
    "「移到回收站」是软删除：整个会话（含原始视频）进 data/_trash，之后能在数据管理里恢复。「改装置模式…」会把会话归到对应装置分区（data/stereo/parallel 或 angled）；「整理旧会话…」一次性把**已记录模式**的旧会话搬进分区（没记录的那些不会动，需要你逐条判断）。":
        "Move to recycle bin is a soft delete: the whole session (including "
        "raw video) goes to data/_trash and can be restored from data "
        "management. Change rig mode files the session under the matching rig "
        "partition (data/stereo/parallel or angled); Tidy old sessions moves "
        "old sessions with a recorded mode into partitions in one pass (those "
        "without a recorded mode are left alone for you to judge one by one).",
    "产物：<输出目录>/*.pdf 与 *.png": "Output: <output dir>/*.pdf and *.png",
    "产物：config/world_frame.json": "Output: config/world_frame.json",
    "产物：images/ labels/ dataset.yaml": "Output: images/ labels/ dataset.yaml",
    "产物：权重 + 逐图圆心误差报告": "Output: weights + per-image centre-error report",
    "指针：config/python_env.txt；切换需重启 GUI/launcher":
        "Pointer: config/python_env.txt; restart the GUI/launcher to switch",
    "每种格式各三份：left_camera / right_camera / stereo_rig":
        "Three copies per format: left_camera / right_camera / stereo_rig",
    "这是个独立窗口：调完按 s 保存，按 q 退出":
        "This is a standalone window: press s to save when done, q to quit",

    # ---- 2026-11-24 第二轮：双目窗说明段落 + 动态状态行模板 ----
    "平行双目的前提：两路光轴**近平行**（夹角很小），且基线远小于工作距离。校正后左右图的行是对齐的。":
        "Prerequisite for parallel stereo: the two optical axes are nearly "
        "parallel (tiny angle) and the baseline is far smaller than the "
        "working distance. After rectification the rows of the left/right "
        "images line up.",
    "大角度双目的前提：两路夹角大（接近直角），不必平行、也不必在每个姿态都看到同一块板。深度靠原始像素三角测量。":
        "Prerequisite for wide-angle stereo: the two axes form a large angle "
        "(near a right angle), need not be parallel, and need not both see "
        "the same board at every pose. Depth comes from raw-pixel triangulation.",
    "这一步决定第 4 步能不能用。平行装置只需要 joint；如果两路看不到同一区域，就该去「大角度双目」窗口。":
        "This step decides whether step 4 can be used. A parallel rig only "
        "needs joint; if the two feeds cannot see the same area, use the "
        "Wide-angle Stereo window.",
    "按「两路还能看到多少共同画面」选方法：还能充分共视 → 两路共视；只剩一处能同时看到整块板 → 单板链式；完全看不到同一区域 → 双板链式（要两块刚性固定的板）。链式产物都直接能在第 4 步用。":
        "Choose by how much the two feeds still overlap: ample common view -> "
        "joint capture; only one spot where both see the whole board -> "
        "single-board chain; no common view at all -> dual-board chain (two "
        "rigidly fixed boards). Chain outputs are directly usable in step 4.",
    "离线重建：读两路视频按标定解三维，强制按 {mode} 解算；3D 查看器同屏加载 derived/annotated.mp4，也能用系统播放器单独打开。":
        "Offline reconstruction: read both videos and solve 3D from the "
        "calibration, forcing {mode} solving; the 3D viewer loads "
        "derived/annotated.mp4 side by side, and it can also be opened "
        "standalone in a system player.",
    "高级：采集门限与相机": "Advanced: capture thresholds and cameras",
    "停稳 / 清晰度 / 放宽 / 相机": "Steady / sharpness / relaxed / camera",
    "半径 = 点选球边得到的像素圆半径（seeds.json），和下面两个门限都不是一回事。":
        "Radius = the pixel radius picked on the ball edge (seeds.json); it "
        "is neither of the two thresholds below.",
    "半径锚定门：用左右点选球心 + 物理球直径校验视半径，须先勾「半径锚点门」且点过球心。":
        "Radius-anchor gate: uses the picked centres in both views plus the "
        "physical ball diameter to check the apparent radius; requires the "
        "radius-anchor gate enabled and a centre already picked.",
    "尺寸门自动阶梯：按 4 档上限逐档试探找最大候选；留空像素门限就走它，物理直径不控制尺寸门。":
        "Size-gate auto ladder: probes 4 upper limits to find the largest "
        "candidate; leaving the pixel threshold empty uses it. The physical "
        "diameter does not control the size gate.",
    "装置档案：{prof}": "Rig profile: {prof}",
    "未设置": "not set",
    "标定模式：{mode}": "Calibration mode: {mode}",
    "基线 {base:.0f} mm": "baseline {base:.0f} mm",
    "夹角 {angle:.1f}°": "angle {angle:.1f}°",
    "尚无标定": "no calibration yet",
    "当前已有标定（{mode}）": "existing calibration ({mode})",
    "标定：{existing}。选好方法点「开始标定」即可产出本窗口需要的标定":
        "Calibration: {existing}. Pick a method and click Start calibration "
        "to produce the calibration this window needs",
    "相机：左={left}｜右={right}": "Cameras: left={left} | right={right}",
    "相机：读取失败（config/cameras.json）":
        "Cameras: read failed (config/cameras.json)",
    "第③步录制会用不了：{why}": "Step 3 recording will not work: {why}",
    "高级：半径与直径": "Advanced: radius and diameter",
    "像素门限留空=自动阶梯": "empty pixel threshold = auto ladder",
    "选择会话 · {kind}": "Choose session · {kind}",
    "平行双目 · 视差测深": "Parallel stereo · disparity depth",
    "大角度双目 · 三角测量": "Wide-angle stereo · triangulation",

    # ---- 2026-11-24 全面核对：下拉选项 / 窗口标题 / 步骤文案 / 空状态 ----
    "1 年前的": "1 year ago",
    "30 天前的": "30 days ago",
    "7 天前的": "7 days ago",
    "90 天前的": "90 days ago",
    "angled（大角度）": "angled (wide-angle)",
    "parallel（平行）": "parallel",
    "— 空": "— empty",
    "① 校验数据": "1. Validate data",
    "② 点选球心": "2. Pick ball centre",
    "③ 跑离线三维": "3. Run offline 3D",
    "④ 看三维": "4. View 3D",
    "⑤ 导出标准 JSON": "5. Export standard JSON",
    "○ 已录制": "○ Recorded",
    "◎ 无匹配": "◎ No match",
    "解算被中断，没有结论（可以再点一次）": "The solve was interrupted, so there is no result (you can click again)",
    "解算失败（返回码 {code}）：完整输出在运行日志里，看日志末尾的报错再改参数重跑": "Solve failed (exit code {code}): the full output is in the run log; read the error at the end of the log, fix the parameters and run again",
    "解算结束，但没有读到 traj3d.json：可能只有部分产物，看运行日志确认哪一步没写出": "The solve finished, but traj3d.json could not be read: there may be only partial products; check the run log to see which step did not write its output",
    "状态（→ 表示管线推进顺序）：\n○ 已录制（未点球心） → ◐ 已点选（未跑三维） → ◎ 无匹配（跑过三维但没有匹配点） → ◑ 三维点过少 → ✓ 有三维\n✦ 实时自动（实时双目自动落盘：三维由实时链路自动算出，无需手动点选球心）\n◒ 匹配覆盖偏低（三维有了但覆盖不足，需复查；介于 ◑ 与 ✓ 之间）\n✗ 数据损坏（缺 session.json / 有产物却读不到帧数 / 左右差太多）\n— 没录成（左右都是 0 帧且没有任何产物；不是数据坏了，重录即可）": "Status (→ indicates pipeline advancement sequence):\n○ Recorded (no point on the centre of the sphere) → ◐ Centres picked (3D not run yet) → ◎ No match (3D run but no matched points) → ◑ Too few 3D points → ✓ There is 3D\n✦ Auto realtime (realtime stereo auto-saved: 3D is computed by the realtime pipeline; no manual sphere-centre picking needed)\n◒ Low match coverage (3D exists but coverage is insufficient, review needed; between ◑ and ✓)\n✗ Data corruption (missing session.json/there is a product but the frame count cannot be read/the left and right are too different)\n— Not recorded (both left and right frames are 0 and there are no products; it’s not that the data is corrupted, just re-record)",
    "◐ 已点选": "◐ Centres picked",
    "◑ 三维点过少": "◑ Too few 3D points",
    "✓ 有3D": "✓ 3D available",
    "✗ 坏": "✗ Bad",
    "全部（不按时间筛）": "All (no date filter)",
    "实时（相机）": "Live (camera)",
    "单目 · 球径先验测深": "Monocular · depth from ball diameter prior",
    "会话工作台": "Session workbench",
    "打开标注视频": "Open annotated video",
    "镜面金属球": "Mirror-finish metal ball",
    "纯色塑料球": "Solid-color plastic ball",
    "自定义": "Custom",
    "校验数据": "Validate data",
    "运行中": "Running",
    "运行中（外部）": "Running (external)",
    "新目录名": "New directory name",
    "标签（可空；会写进 session.json）": "Label (optional; saved in session.json)",
    "录多久（秒，1–600）？": "How long to record (seconds, 1–600)?",
    "输入 DELETE 确认永久删除：": "Type DELETE to confirm permanent deletion:",
    "两镜头中心距（基线 B，毫米）：":
        "Distance between camera centres (baseline B, mm):",
    "球到相机的工作距离（D，米）：":
        "Ball-to-camera working distance (D, m):",
    "（没有会话）": "(No sessions)",
    "（这个时间范围内没有可清理的东西）":
        "(Nothing to clean in this time range)",
    "（这个目录下还没有会话）": "(No sessions in this directory yet)",
    "「#编号」只用实测采集索引；角色对上不代表能出图（没开过相机），要确认点「换相机…」。":
        "Use #index only for a measured capture index; a matching role does "
        "not prove the camera can produce frames (it has never been opened). "
        "Confirm with Change camera….",
    "在这一帧的左图、右图上各点一次球心，存成 derived/seeds.json。金属球可以跳过（metal 自动检测），点了就会改用 specular 跟踪；彩色球不需要它。":
        "Click the ball centre once in each of the left and right images of this "
        "frame; they are saved to derived/seeds.json. Metal balls can skip this "
        "(the metal detector runs automatically); picking switches tracking to "
        "specular. Color balls do not need it.",
    "读两路视频，按标定解出三维轨迹，写出 traj3d.json 与 visualization.json。「球种类」决定检测方法：镜面金属球默认 metal（不用点选，自动检测；纯色背景走色差，有纹理的背景走「高光 + 环形边界」）；点过球心则改用 specular 跟踪。纯色塑料球 = color + 取色方式（auto / 颜色预设），球色要和背景分得开。":
        "Read both videos and solve the 3D trajectory from the calibration, "
        "writing traj3d.json and visualization.json. Ball kind selects the "
        "detector: mirror metal ball defaults to metal (automatic, no picking; "
        "colour difference on plain backgrounds, highlight + circular boundary on "
        "textured ones), and switches to specular tracking once a centre is "
        "picked. Solid-color plastic ball = color plus a colour mode (auto or a "
        "color preset), with the ball color distinct from the background.",
    "读两路视频，按标定解出三维轨迹，写出 traj3d.json 与 visualization.json。「球种类」决定检测方法：镜面金属球 = specular，必须先做第 ② 步点选球心；纯色塑料球 = color + 取色方式（auto / 颜色预设），球色要和背景分得开。点选球心会交给当前方法：specular 用它跟踪，color 用它取色并锚定半径。":
        "Read both videos and solve the 3D trajectory from the calibration, "
        "writing traj3d.json and visualization.json. Ball kind selects the "
        "detector: mirror metal ball = specular and requires step 2 Pick ball "
        "centre first; solid-color plastic ball = color plus a color preset, "
        "with the ball color distinct from the background. Picked centres go "
        "to the current method: specular tracks with them; color uses them for "
        "color sampling and radius anchoring.",
    "把 traj3d 写成统一的 visualization.json（含 CSV 与示意图），给别的程序读。第 ③ 步已经写过一份，这一步是重新导出。":
        "Write traj3d as the unified visualization.json (with CSV and a preview "
        "image) for other programs. Step 3 already wrote one; this step "
        "re-exports it.",
    "在这一帧的左图、右图上各点一次球心，存成 derived/seeds.json。只有金属球（specular 检测）需要它；彩色球可以跳过。":
        "Click the ball centre once on each of the left and right images; this "
        "is saved as derived/seeds.json. Only metal balls (specular detection) "
        "need it; color balls can skip it.",
    "3D 查看器读的是这段会话的 visualization.json；标注视频用系统播放器打开，用来核对轨迹有没有跳到别的物体上。":
        "The 3D viewer reads this session's visualization.json; the annotated "
        "video opens in the system player so you can check whether the track "
        "jumps to another object.",
    "先看这段会话本身有没有问题：左右帧数是否一致、同步是否可信、视频是否几乎全黑。坏数据进三维只会得到一条看起来像结果的错轨迹。":
        "First check the session itself: whether left/right frame counts match, "
        "whether sync is trustworthy, and whether the video is almost entirely "
        "black. Bad data only produces a plausible-looking wrong 3D track.",
    "球颜色不突出时 color 会 0 检出（本机实测 0/40 帧），改 hough（95%）或 fusion（82.5%）。smart = 先 color，0 检出自动换 hough 重跑一遍。":
        "When the ball color is not distinctive, color may detect 0 frames "
        "(0/40 measured here); use hough (95%) or fusion (82.5%). smart runs "
        "color first and automatically retries with hough when it finds nothing.",
    "纯色塑料球靠颜色分割：球的颜色要和背景分得开（同色背景会把整片区域当成球）。颜色预设选「自动取色」（按画面估主色，不用知道球色）或选一个贴合的球色；不选则用配置里的白球预设。":
        "Solid-color plastic balls are segmented by color: the ball color must "
        "stand out from the background (a same-color background becomes the "
        "ball). Choose Auto color in the color preset (estimates the dominant "
        "color from the frame; no need to know the ball color) or a matching "
        "ball color; otherwise the white-ball preset from config is used.",
    "自定义：检测方法直接取注册表里的实现；换一种球就换一个方法。":
        "Custom: use the detector implementation from the registry directly; "
        "change the method when you change the ball.",
    "镜面金属球只有高光能定位：先「点选球心」人工点一次球心再识别，否则自动检测找不到球（实测 288 帧里 color 落在球上 0 帧）。":
        "A mirror-finish metal ball can only be located by its highlight: click "
        "Pick ball centre once before detection, otherwise automatic detection "
        "will not find the ball (measured: color found the ball in 0 of 288 "
        "frames).",
    "session.json 里左右帧数是 0，这段会话可能是录到一半中断的":
        "session.json reports 0 frames on both sides; this session may have "
        "been interrupted mid-recording",
    "目录名（可用 / 一次建多级，例如 实验1/梨子）":
        "Directory name (use / to create multiple levels, e.g. experiment1/pears)",
    "中文": "Chinese",
    "自动取色": "Auto color",
    "红球": "Red ball", "橙球": "Orange ball", "黄球": "Yellow ball",
    "绿球": "Green ball", "青球": "Cyan ball", "蓝球": "Blue ball",
    "紫球": "Purple ball", "白球": "White ball", "黑球": "Black ball",
    "开始录制（先看状态条）": "Start recording (check the status bar first)",
    "实时 3D（先看状态条）": "Live 3D (check the status bar first)",
    # 高速档勾选框（2026-11-30，B-217）。英文刻意保留"must recalibrate"：
    # 勾了会改开 720x300，image_size 一变旧标定立刻作废 —— 这是这个
    # 开关最容易被忽略的后果，不能翻成轻描淡写的 "high speed mode"。
    "高速档（须按该档重标）":
        "High-speed mode (recalibrate at this size)",
    "高级：棋盘尺寸与替代标定":
        "Advanced: checkerboard size and alternative calibration",
    "五步分别做什么": "What the five steps do",
    "每步在干什么、什么时候能点": "What each step does and when it becomes available",
    "内参：": "Intrinsics: ", "相机：": "Cameras: ",
    "自动挑（优先外接）": "Auto-select (prefer external)",
    "{cam}（按实测采集索引，不依赖角色绑定）｜未开相机验证":
        "{cam} (measured capture index; not role-bound) | not opened yet",
    "{cam}（读 config/cameras.json 失败）":
        "{cam} (failed to read config/cameras.json)",
    "{base}｜这台当前不在线，换「#编号」那个选项或重新 pin":
        "{base} | this camera is offline; choose a #index option or pin it again",
    "{base}｜设备还没枚举到": "{base} | device enumeration has not finished",
    "{base}｜未开相机验证": "{base} | not opened yet",
    "{role}：未固定（启动时自动挑）": "{role}: not pinned (auto-select at startup)",
    "{role}：未固定": "{role}: not pinned",
    "未知型号": "unknown model", "不在线": "offline",
    "编号 {n}": "PnP order {n}", "未确认": "unverified",
    "采集 #{n}": "capture #{n}", "采集索引未实测": "capture index not measured",
    "共 {n} 条说明": "{n} help entries",
    "搜到 {n} 条": "{n} results",
    "帧数 {left}/{right}　帧率 {fps:.1f} fps　模式 {mode}":
        "Frames {left}/{right}  ·  {fps:.1f} fps  ·  {mode} mode",
    "同步 {method}{offset:+d}（置信度 {conf:.2f}）":
        "Sync {method}{offset:+d} (confidence {conf:.2f})",
    "匹配 {matched}/{total}": "Matched {matched}/{total}",
    "残差中位 {median:.2f} px": "median residual {median:.2f} px",
    "问题：{text}": "Problems: {text}",
    "界面语言已切换为 {lang}": "Interface language switched to {lang}",
    "{v} 未绑定": "{v} is not bound",
    "{v}（{label}）采集索引未实测":
        "{v} ({label}): capture index not measured",
    "相机：{missing} —— 先跑 python apps/tools/cameras.py identify":
        "Cameras: {missing} - run python apps/tools/cameras.py identify first",
    "相机：左={left}｜右={right}": "Cameras: left={left} | right={right}",
    "相机：读取失败（config/cameras.json）":
        "Cameras: failed to read config/cameras.json",
    "相机：读取中…": "Cameras: reading…",
    "相机枚举完成：{online} 台在线{note}；「#编号」只在采集索引实测后出现，没实测先跑 cameras.py identify":
        "Camera enumeration finished: {online} online{note}; #index appears only "
        "after a measured capture index; if it is not measured, run "
        "cameras.py identify first",
    "名义 {nominal:g} mm 的球在这套检测器下约填 {effective:g} mm —— "
    "高光半径偏小 {shrink:.1f}%，填名义值会让深度偏大 {bias:.1f}%":
        "For a nominal {nominal:g} mm ball this detector wants about "
        "{effective:g} mm: the highlight radius is {shrink:.1f}% small, and "
        "entering the nominal value makes depth {bias:.1f}% too large",
    "误差预算（半径噪声 0.2 px、球径误差 0.2 mm、焦距 1%；{src}）：{parts}":
        "Error budget (radius noise 0.2 px, diameter error 0.2 mm, focal length "
        "1%; {src}): {parts}",
    "半径系统偏差：填名义直径（不是有效值）→ 深度额外 +{pct:.1f}%（1 m 处约 {mm:.0f} mm；实测）":
        "Radius systematic bias: entering the nominal diameter (not the "
        "effective value) adds {pct:.1f}% depth error (about {mm:.0f} mm at "
        "1 m; measured)",
    "球径那一栏是空的，所以算不了误差预算 —— 填毫米数，这颗球填 {effective:g}（有效值）；留空也行，识别时会按 {effective:g} mm 算":
        "The ball diameter field is empty, so the error budget cannot be "
        "computed. Enter millimetres; for this ball use {effective:g} (the "
        "effective value). Leaving it empty is allowed: detection will use "
        "{effective:g} mm.",
    "球径那一栏「{raw}」不是数字，所以算不了误差预算 —— 这里填毫米（例如 {effective:g}），不是 {metres:.4f}（米是命令行那边的单位，界面只认 mm）。改完这一行会自动重算":
        "The ball diameter field \"{raw}\" is not a number, so the error budget "
        "cannot be computed. Enter millimetres here (for example {effective:g}), "
        "not {metres:.4f} (metres are used on the command line; this window "
        "accepts mm only). This line recalculates when you change it.",
    "焦距未标定，按 60° 视场估（fx≈1663 px）":
        "Focal length is not calibrated; estimating from a 60° field of view "
        "(fx≈1663 px)",
    "按 fx = {fx:.0f} px 算": "using fx = {fx:.0f} px",
    "{secs} 秒": "{secs} s",
    "「{secs}」不是数字，按 10 秒":
        "\"{secs}\" is not a number; using 10 seconds",
    "高级：录制时长、检测器说明、会话位置":
        "Advanced: recording duration, detector notes, session location",
    "还没有选中会话。": "No session selected.",
    "还没有会话：先去双目窗录一段，或在双目窗第 ④ 步跑一次离线三维，回来这里就有历史会话可选。":
        "No sessions yet: record one in the stereo window, or run offline 3D "
        "from step 4 there; historical sessions will appear here.",
    "这段会话的数据有问题，先按上面的问题修（重录或修 session.json），别进三维。":
        "This session has data problems. Fix the issues above (re-record or "
        "repair session.json) before running 3D.",
    "这段会话没录成（左右两路都是 0 帧），直接重录即可，不用修数据。":
        "This session was not recorded (0 frames on both sides); record it "
        "again rather than repairing the data.",
    "下一步：① 校验数据；金属球（specular）要在 ② 点选球心后才能跑第 ③ 步。":
        "Next: 1) Validate data; for a metal ball (specular), pick the ball "
        "centre in step 2 before running step 3.",
    "下一步：③ 跑离线三维。": "Next: 3) Run offline 3D.",
    "三维跑出来了但匹配点太少（画不出轨迹）。下一步：确认 ② 的球心选对、换检测方法重跑 ③；④ 仍可打开查看器看那些散点落在哪。":
        "3D finished but too few points matched (no track can be drawn). Next: "
        "check the centres picked in step 2 and rerun step 3 with another "
        "detector; step 4 can still open the viewer to see where those points "
        "land.",
    "下一步：④ 看三维；⑤ 可重新导出标准 JSON。":
        "Next: 4) View 3D; 5) re-export the standard JSON if needed.",
    "点选球心 seeds.json": "Ball centres seeds.json",
    "轨迹 traj3d.json": "Trajectory traj3d.json",
    "三维 visualization.json": "3D visualization.json",
    "标注视频 annotated.mp4": "Annotated video annotated.mp4",
    "缺视频帧数": "Missing frame counts",
    "未同步（sync=none）": "Not synchronized (sync=none)",
    "视频几乎全黑": "Video is almost entirely black",
    "三维轨迹没有匹配点": "3D trajectory has no matched points",
    "尚未跑离线双目": "Offline stereo has not been run",
    "未点选球心 seed": "Ball-centre seed not picked",
    "缺 session.json": "Missing session.json",
    "session.json 不是对象": "session.json is not an object",
    "traj3d.csv 读不了": "Cannot read traj3d.csv",
    "录制未完成：左右两路都是 0 帧（视频只有文件头）":
        "Recording did not complete: 0 frames on both sides (video has only a header)",
    "左右帧数差 {diff}（超过 {tol}）：有一路明显掉帧，三维会断续":
        "Left/right frame difference {diff} (over {tol}): one side dropped "
        "frames; 3D will be discontinuous",
    "左右帧数差 {diff} 帧（管线按短的那路跑，可继续）":
        "Left/right frame difference {diff} frames (pipeline uses the shorter "
        "side and can continue)",
    "session.json 读不了：{exc}": "Cannot read session.json: {exc}",
    "traj3d.json 读不了：{exc}": "Cannot read traj3d.json: {exc}",
    "traj3d.csv 读不了：{exc}": "Cannot read traj3d.csv: {exc}",
    "traj3d.json 已损坏，改用 traj3d.csv 统计：{total} 帧，匹配 {matched}（原文件未改动）":
        "traj3d.json is damaged; falling back to traj3d.csv: {total} frames, "
        "{matched} matched (original files left untouched)",
    "traj3d.csv 也不能作为轨迹证据（缺表头或没有数据行）":
        "traj3d.csv cannot serve as trajectory evidence either "
        "(missing header or no data rows)",
    "traj3d.json 已损坏，按 traj3d.csv 内存回退（原文件未改动）":
        "traj3d.json is damaged; using traj3d.csv in memory "
        "(original files left untouched)",
    "质检结论 {verdict}：录像几何与标定不一致，结果仅供参考":
        "Quality verdict {verdict}: recording geometry does not match the "
        "calibration; results are for reference only",
    "质检结论 {verdict}：结果仅供参考":
        "Quality verdict {verdict}: results are for reference only",
    "三维匹配点过少：{matched}/{total}（{percent:.1f}%，低于 {threshold:g}%），轨迹画不出来；检查球心是否选对 / 换检测方法重跑 / 标定是否匹配":
        "Too few 3D matches: {matched}/{total} ({percent:.1f}%, below "
        "{threshold:g}%); no track can be drawn. Check the picked ball "
        "centres, rerun with another detector, and verify the calibration.",
    "跑过三维，但缺 traj3d.json / traj3d.csv（只剩可视化或标注视频），匹配率无法判定；建议用同一份 seeds 重跑一次离线三维":
        "3D was run but traj3d.json / traj3d.csv are missing (only "
        "visualization/annotated video remain); the match rate cannot be "
        "determined. Rerun offline 3D with the same seeds.",
    # ---- 2026-11-24：弹窗专项（装置档案 / FOV / 工具台 / 垃圾清理）----
    "采集档": "Capture profile", "标定实测": "Calibration measurements",
    "—（按标定）": "— (from calibration)",
    "当前装置：{name}": "Active rig: {name}",
    "当前装置：{name}　模式：{mode}": "Active rig: {name}  ·  mode: {mode}",
    "首次启动：已自动创建并选中装置档案「{name}」。点「装置档案」查看/切换；下一步请先给这台装置标定。":
        "First run: created and selected rig profile \"{name}\". Open \"Rig profiles\" to view or switch; next, calibrate this rig.",
    "尺度 left→right": "Scale left→right", "等效放大": "Effective zoom",
    "裁剪矩形": "Crop rectangle", "共同输出尺寸": "Common output size",
    "测量时分辨率": "Resolution at measurement", "估计质量": "Estimated quality",
    "测量时间": "Measured at", "来源": "Source",
    "大角度（angled）": "Wide-angle (angled)",
    "平行（parallel）": "Parallel (parallel)",
    "世界 Z 轴": "World Z axis", "标定文件": "Calibration file",
    "只统计不写文件（先看有多少可用帧）":
        "Count only, write no files (check usable frames first)",
    "当前：{path}": "Current: {path}",
    "未登记（由启动器/安装器决定）": "not registered (set by launcher/installer)",
    "还没有装置档案 —— 点「新建装置…」建一条（如「平行装置」「90度装置」），各配一份标定":
        "No rig profiles yet - click New rig… to create one (for example "
        "Parallel rig or 90° rig), each with its own calibration",
    "项": "Item", "档": "Tier", "体积": "Size", "最新的一个": "Newest",
    "文件": "Files", "推荐": "Recommended", "谨慎": "Caution",
    "彻底删": "Permanent delete", "（不动）": " (muted)",
    "今天": "today", "昨天": "yesterday",
    "{n} 天前": "{n} days ago", "{n} 个月前": "{n} months ago",
    "{n} 年前": "{n} years ago",
    "Python 字节码缓存": "Python bytecode cache",
    "临时文件残留": "Temporary file leftovers",
    "会话元数据备份": "Session metadata backups",
    "回收站（data/_trash）": "Recycle bin (data/_trash)",
    "outputs/logs（旧日志位置）": "outputs/logs (old log location)",
    "outputs 根下的临时文件": "Temporary files at the outputs root",
    "outputs 根下的其他散落文件": "Other loose files at the outputs root",
    "未标定": "Not calibrated", "已标定": "Calibrated",
    "路径不符": "Path mismatch", "模式冲突": "Mode conflict",
    "全部会话": "All sessions",
    "自动核对：配置读不出来": "Auto-check: cannot read the configuration",
    "自动核对：": "Auto-check: ",
    "未配置": "not configured",
    "{role}={label} 一致": "{role}={label}: match",
    "{role}={label} 采集索引未实测": "{role}={label}: capture index not measured",
    "{role}={label} 不在线/身份变了": "{role}={label}: offline or identity changed",
    "已选 {chosen} 项 / {files} 个文件 / {size}　｜　推荐档 {safe_size}（{safe_n} 项）　谨慎档 {warn_size}（{warn_n} 项）":
        "Selected {chosen} items / {files} files / {size}  |  Recommended: "
        "{safe_size} ({safe_n} items)  Caution: {warn_size} ({warn_n} items)",
    "，其中 {n} 项是「看起来像数据」被自动降级的":
        "; {n} of them were automatically downgraded as \"looks like data\"",
    "　｜　另有 {size}（{files} 个文件）比所选时间范围新，已筛掉":
        "  |  {size} ({files} files) are newer than the selected time range and were filtered out",
    "找不到的位置：{text}": "Missing locations: {text}",
    "选中的「回收站」是彻底删除，删了不可恢复。":
        "The selected Recycle bin entries are permanently deleted and cannot be recovered.",
    "「推荐」= 删了下次跑就有；「谨慎」= 删了要重跑/重拍才能再生；右键某行可「标为不动」。":
        "Recommended = regenerated on the next run; Caution = needs a rerun or "
        "reshoot; right-click a row to mark it as muted.",
    "还原": "Restore", "全屏": "Fullscreen",
    "sessions 根目录：{path}": "sessions root: {path}",
    "回收站：{path}": "Recycle bin: {path}",
    "整个会话（含原始视频）": "Whole session (including raw video)",
    "只清派生结果（derived/）": "Derived results only (derived/)",
    "清理方式": "Cleanup mode", "保留最新": "Keep newest",
    "个（按会话名倒序；0=不保留）":
        " (newest first by session name; 0 = keep none)",
    "预览失败：{exc}": "Preview failed: {exc}",
    "{sessions} 个会话 / {files} 个文件 / {size}":
        "{sessions} sessions / {files} files / {size}",
    "将移动 {summary}；跳过 {n} 项":
        "Will move {summary}; skipping {n} items",
    "清理会话（先移到回收站）": "Clean sessions (move to recycle bin first)",
    "回收站": "Recycle bin",
    "全部会话 ({n})": "All sessions ({n})",
    "平行双目": "Parallel stereo", "大角度双目": "Wide-angle stereo",
    "散会话": "Loose sessions",
    "已选 {chosen} / {total} 个会话\n预计原始数据 {size}":
        "Selected {chosen} / {total} sessions\nEstimated raw data: {size}",
    "选": "Select", "时间": "Time", "大小": "Size",
    "会话元数据（session.json + 时间戳）":
        "Session metadata (session.json + timestamps)",
    "标准派生数据（seeds / traj3d / visualization / CSV）":
        "Standard derived data (seeds / traj3d / visualization / CSV)",
    "派生图（traj3d.png / sync_brightness.png）":
        "Derived plots (traj3d.png / sync_brightness.png)",
    "标注视频（有画面，含隐私风险）":
        "Annotated video (contains imagery; privacy risk)",
    "原始双目视频（很大，有画面，含隐私风险）":
        "Raw stereo videos (large, contain imagery; privacy risk)",
    "该会话的标定参数（JSON/NPZ）": "This session's calibration parameters (JSON/NPZ)",
    "移除相机 identity/name/port": "Remove camera identity/name/port",
    "移除会话 label/notes": "Remove session label/notes",
    "移除 OS platform": "Remove OS platform",
    "批次": "Batch", "方式": "Mode", "项数": "Items",
    # ---- 2026-11-24：3D 查看器 ----
    "[单目]": "[Mono]", "[双目]": "[Stereo]",
    "[降级]": "[Degraded]",
    "3D 轨迹 · {kind}{session} · {n} points":
        "3D trajectory · {kind}{session} · {n} points",
    "共 {n} 个会话有结果（单目 + 双目）":
        "{n} sessions have results (mono + stereo)",
    "没有找到会话结果（data/stereo、data/mono 下都没有 derived/）":
        "No session results found (no derived/ under data/stereo or data/mono)",
    "这段会话没有标注视频": "This session has no annotated video",
    "用系统播放器打开视频（{reason}）":
        "Open video in system player ({reason})",
    "视频不是左右并排（{w}x{h}），按 2:1 切分会错":
        "Video is not side-by-side ({w}x{h}); slicing at 2:1 would be wrong",
    "单目深度由球径先验得到（D={d} mm，Z=f·D/(2r)），尺度依赖这个数；不是视差测量":
        "Monocular depth comes from the ball-diameter prior (D={d} mm, "
        "Z=f·D/(2r)); its scale depends on this value and is not a disparity "
        "measurement",
    "XY 平面": "XY plane", "XZ 平面": "XZ plane", "YZ 平面": "YZ plane",
    "没有可用的三维点": "no usable 3D points",
    "没有三维结果：{reason}{extra}   可查看会话信息 / 视频，若有":
        "No 3D result: {reason}{extra}   You can still view session info / video, if available",
    "   会话：{path}": "   Session: {path}",
    "   （有视频，可在下方查看）": "   (has video; see below)",
    "frame {frame}   t={t:.3f}s   X={x:.4f}  Y={y:.4f}  Z={z:.4f} m   "
    "模式={mode}   坐标={coord}   视角 {elev:.0f}/{azim:.0f}/{roll:.0f}°":
        "frame {frame}   t={t:.3f}s   X={x:.4f}  Y={y:.4f}  Z={z:.4f} m   "
        "mode={mode}   coordinates={coord}   view {elev:.0f}/{azim:.0f}/{roll:.0f}°",

    # ---- 2026-11-24：状态条 / 弹窗动态句（整句模板，数据保持原文）----
    "内参标定失败（返回码 {code}）：{tail} —— 常见原因是标定图不够或姿态太单一（要 8 个以上不同角度）；{log}":
        "Intrinsic calibration failed (exit code {code}): {tail} - usually too "
        "few images or poses (need at least 8 different angles); {log}",
    "已启动实时识别（球径按 {d} mm 传给命令行 {m} m），画面在它自己的窗口里；要停请到「任务管理器和运行日志」里中断":
        "Live detection started (diameter {d} mm sent to the command line as "
        "{m} m); video is in its own window. Stop it from Task manager and run log.",
    "种子已存：{path}（球心 x,y 半径 = {value}）。点「开始识别」就按它跟踪，本次用检测器 {det}（{how}）{pref}":
        "Seed saved: {path} (ball centre x,y radius = {value}). Click Start "
        "detection to track from it; this run uses detector {det} ({how}){pref}",
    "种子是在 {w}x{h} 上点的，这段录像是 {w2}x{h2}，坐标对不上，退回自动检测":
        "The seed was picked at {w}x{h} but this recording is {w2}x{h2}; "
        "coordinates do not match, so automatic detection is used",
    "已启动离线单目：{path}（检测器 {method}）；结果写进 {derived}/（跑完摘要会变成「已检测」，那时才能点「看 3D」）":
        "Offline monocular started: {path} (detector {method}); results go to "
        "{derived}/ (the summary becomes Detected when done, then View 3D is enabled)",
    "「{title}」失败（返回码 {code}）：{tail} —— {log}":
        "\"{title}\" failed (exit code {code}): {tail} - {log}",
    "「{title}」{reason}（返回码 {code}），没跑完就没结果 —— {log}":
        "\"{title}\" {reason} (exit code {code}); no result without a full run - {log}",
    "已打开 3D 查看器：{path}（单目深度由球径先验得到，D={d} mm；不是视差测量）":
        "3D viewer opened: {path} (monocular depth comes from the ball-diameter "
        "prior, D={d} mm; not a disparity measurement)",
    "{id}：结果已写进 derived/（annotated.mp4 + traj.csv + visualization.json）；点「看 3D」看图":
        "{id}: results written to derived/ (annotated.mp4 + traj.csv + "
        "visualization.json); click View 3D to see them",
    "录制没成功（返回码 {code}）：{tail} —— {log}":
        "Recording failed (exit code {code}): {tail} - {log}",
    "已开始录制 {secs} 秒 → {path}/（有倒计时，看到 REC 才开始动）。录完点「开始识别」直接检测这段会话":
        "Recording started for {secs} s → {path}/ (wait for the countdown and "
        "REC). When done, click Start detection to process this session.",
    "旧默认球直径 {d} mm 已清空 —— 球径现在没有默认值，请按实际球的直径（毫米）重填；单目测深 Z 对它是 1:1 的":
        "The old default ball diameter {d} mm was cleared - there is no default "
        "now. Enter the real diameter in millimetres; monocular depth Z scales "
        "1:1 with it.",
    "把整个会话目录 {id} 移到回收站吗？":
        "Move the whole session directory {id} to the recycle bin?",
    "「{title}」完成（返回码 0）：{tail} —— {log}":
        "\"{title}\" completed (exit code 0): {tail} - {log}",
    "新的会话会建在 {root}/<时间戳>/，以前录的还在原位置（点「选择…」只看这个目录下的）":
        "New sessions go to {root}/<timestamp>/; older recordings stay where "
        "they are (Select… only lists this directory).",
    "试开结束，但日志尾既没「打不开」也没「实测帧率」：{tail} —— 开日志看完整输出 {log}":
        "The test open ended without either Cannot open or a measured frame "
        "rate: {tail} - open the log for the full output {log}",
    "离线检测失败（返回码 {code}）：{tail} —— {log}":
        "Offline detection failed (exit code {code}): {tail} - {log}",
    "已开始拍图：板停稳会自动存，存够 {n} 张结束。本次图单独存 {dir}":
        "Capture started: steady frames are saved automatically until {n} "
        "images. This set is stored separately in {dir}",
    "已移到回收站：{path}/{name}（要恢复请用数据管理里的回收站）":
        "Moved to the recycle bin: {path}/{name} (restore it from Data management → Recycle bin)",
    "录好了：{summary}{note}。点「开始识别」（来源「离线」）开始检测，结果写进 derived/":
        "Recorded: {summary}{note}. Click Start detection (source Offline) to "
        "process it; results go to derived/.",
    "。注意：角色 {cam} 指向的相机当前不在线，录制多半开不出画面 —— 换「#编号」那个选项更稳":
        ". Note: the camera for role {cam} is offline; recording will probably "
        "produce no frames - choose a #index option instead.",
    "当前会话换成 {id}（{state}）；「开始识别」（来源「离线」）会直接处理它{note}":
        "Current session is now {id} ({state}); Start detection (source "
        "Offline) will process it directly{note}",
    "上次选的相机角色 {saved} 当前不在线，已改成 {default}（pin 好以后可以再选回来）":
        "The previously selected camera role {saved} is offline; switched to "
        "{default} (pin it again to use it later)",
    "试开结果：这台打不开 —— {tail} —— {log}":
        "Test open: this camera cannot open - {tail} - {log}",
    "因球种需要，本次临时用检测器 {chosen} （你的偏好 {method} 不变，下次打开仍按偏好）":
        "This run temporarily uses detector {chosen} for the ball kind (your "
        "preference {method} is unchanged for next time)",
    "建不了会话目录（{root}）：{exc}":
        "Cannot create the session directory ({root}): {exc}",
    "已换到 {root}；这里列出的是新目录下的会话":
        "Switched to {root}; the sessions listed here come from the new directory",
    "球径那一栏「{raw}」不是有效的毫米数 —— 这里填毫米（例如 25），不是 0.025":
        "The ball diameter field \"{raw}\" is not a valid millimetre value - "
        "enter millimetres here (for example 25), not 0.025",
    "当前会话 {id}：目录已就绪，还没录到视频（录制会写 clip.mkv）":
        "Current session {id}: directory is ready, but no video yet "
        "(recording writes clip.mkv)",
    "（设备列表读不到：{exc}，只能按角色选）":
        "(Cannot read the device list: {exc}; only role selection is available)",
    "种子文件读不了（{exc}），退回自动检测":
        "Cannot read the seed file ({exc}); falling back to automatic detection",
    "内参标定完成，已重新读取标定值（第①步那行会跟着变）；{note}":
        "Intrinsic calibration complete; calibration values were reloaded "
        "(the line in step 1 updates too); {note}",
    "（session.json 没写成：{exc}；视频本身不受影响）":
        "(session.json was not written: {exc}; the video itself is unaffected)",
    "fx 那一栏「{raw}」不是数字，已忽略，仍用{tail}":
        "The fx field \"{raw}\" is not a number and was ignored; still using {tail}",
    "。用你点的种子跟踪（{seed}），不再自动检测":
        ". Tracking from your picked seed ({seed}); automatic detection is disabled.",
    "当前会话 {id} 有问题：{error}":
        "Current session {id} has a problem: {error}",
    "当前会话有问题：{error}{note}":
        "Current session has a problem: {error}{note}",
    "；你的偏好 {pref} 不变，下次打开仍按偏好":
        "; your preference {pref} is unchanged and will be used next time",
    "日志 {path}": "log {path}",
    "标定值 fx={value}": "calibrated fx={value}",
    "。注意：{note}": ". Note: {note}",
    "质量状态：{grade}": "Quality: {grade}",
    "没移成：{exc}": "Move failed: {exc}",
    "已停掉本窗口的 {n} 个任务": "Stopped {n} tasks from this window",
    "有 {n} 个任务在运行，其中可能有相机或标定程序。\n是 = 中断它们并退出；否 = 保持窗口打开、任务继续运行。\n\n如果你只是想收起某个子窗口，请关那个子窗口，不要关这里。":
        "There are {n} running tasks, possibly cameras or calibration jobs.\n"
        "Yes = stop them and exit; No = keep this window open and let them run.\n\n"
        "If you only want to hide a child window, close that window instead of this one.",
    "恢复批次？\n{name}": "Restore this batch?\n{name}",
    "已恢复 {n} 个目录。": "Restored {n} directories.",
    "这会永久删除：\n{path}\n不可恢复。继续？":
        "This permanently deletes:\n{path}\nIt cannot be recovered. Continue?",
    "批次：{batch}\n\n可在数据管理的『回收站』恢复或彻底删除。":
        "Batch: {batch}\n\nRestore or permanently delete it from Data management → Recycle bin.",
    "没有删除。": "Nothing was deleted.",
    "先选一个批次。": "Select a batch first.",
    "没有可移动的目录。": "There are no directories to move.",

    # ---- 2026-11-24：双目/工作台/数据管理的常用动态句 ----
    "球心已保存：{file}；现在跑第 ④ 步会用当前球种类的方法解算（镜面球 specular / 纯色球 color）。想同时用「半径锚点门」，把它勾上再跑（不勾就只是普通点选）":
        "Ball centres saved: {file}. Step 4 now uses the current ball kind "
        "(specular for metal / color for solid colors). To also use the "
        "radius-anchor gate, enable it before running (otherwise this is a "
        "plain centre pick).",
    "两台实际档不一致：{a}={aw}x{ah}，{b}={bw}x{bh}；双路必须同档，未填入。请把两台设成同一个模式后再试":
        "The two actual modes differ: {a}={aw}x{ah}, {b}={bw}x{bh}; both "
        "cameras must use the same mode. Set them to the same mode and retry.",
    "正在检查装置 {left} / {right}（只报告，不改配置）：会开两路取景窗，举着棋盘慢慢移动，按 q 可提前结束。结论会写回这里":
        "Checking rig {left} / {right} (report only, no config changes): two "
        "preview windows open; move the board slowly, press q to finish early. "
        "The conclusion is written here.",
    "正在按 {mode} 解算 {path}（检测方法 {method}）{tail}…":
        "Solving {path} as {mode} (detector {method}){tail}…",
    "正在标定会话 {path} 的图…": "Calibrating images from session {path}…",
    "标定完成。{note}{tail}": "Calibration complete. {note}{tail}",
    "重建完成{note}": "Reconstruction complete{note}",
    "已选会话：{name}": "Selected session: {name}",
    "先选一个会话（点「选择…」）": "Select a session first (click Select…)",
    "这不是会话目录（缺 session.json）：{name}":
        "This is not a session directory (missing session.json): {name}",
    "会话目录不见了：{path}": "Session directory disappeared: {path}",
    "正在解算 {id}（检测方法 {method}）；跑完 ④ 的按钮会自动亮起":
        "Solving {id} (detector {method}); the step 4 buttons enable when done",
    "球心已保存：{file}；现在可以跑第 ③ 步":
        "Ball centres saved: {file}; step 3 can run now",
    "正在打开 3D 查看器：{name}": "Opening 3D viewer: {name}",
    "这个平台不能直接开视频，文件在：{path}":
        "This platform cannot open video directly; file: {path}",
    "已用系统播放器打开 {name}": "Opened {name} in the system player",
    "打不开 {name}：{exc}": "Cannot open {name}: {exc}",
    "正在校验这段会话，逐项结果会写到运行日志":
        "Validating this session; each result goes to the run log",
    "数据校验失败（没通过）：看运行日志里它列的每一项问题":
        "Data validation failed: see each problem listed in the run log",
    "导出标准数据 {id}": "Export standard data {id}",
    "一键全流程 {id}": "One-click full pipeline {id}",
    "校验数据 {id}": "Validate data {id}",
    "离线三维 {id}": "Offline 3D {id}",
    "正在导出 visualization.json / CSV / 示意图":
        "Exporting visualization.json / CSV / preview image",
    "导出失败：看运行日志里它的报错":
        "Export failed: see the error in the run log",
    "当前：{path}": "Current: {path}",
    "已更新 {id}（备份：{name}）": "Updated {id} (backup: {name})",
    "已更新 {id}（备份：未找到）": "Updated {id} (backup: not found)",
    "完成：{name}  {size}": "Completed: {name}  {size}",
    "失败：{exc}": "Failed: {exc}",
    "正在导出，请先等上一个任务结束":
        "Export in progress; wait for the previous task to finish",
    "正在取消导出，等待当前文件收尾…":
        "Cancelling export; waiting for the current file to finish…",
    "导出中…": "Exporting…",
    "先在列表里选一个会话": "Select a session in the list first",
    "至少选一个导出类别": "Select at least one export category",
    "先勾选至少一个会话": "Select at least one session first",
    "先勾选或选中至少一个会话": "Select at least one session first",
    "先只选一条会话": "Select exactly one session first",
    "先在右边勾选会话": "Select sessions on the right first",
    "先点一行作为起点": "Click a row to set the start first",
    "先点一行作为终点": "Click a row to set the end first",
    "先点第一列勾起点，或先按『设为起点』":
        "Check the start in the first column, or click Set as start first",
    "先选一个目录。": "Select a directory first.",
    "选一个自己建的目录再改名。": "Select a directory you created before renaming.",
    "新目录名": "New directory name",
    "目录名不能为空。": "The directory name cannot be empty.",
    "目录名不能以 / 结尾。": "The directory name cannot end with /.",
    "计划开始时间解析失败：{value}": "Cannot parse the start time: {value}",
    "计划结束时间解析失败：{value}": "Cannot parse the end time: {value}",
    "填一个开始或结束时间，例如 2026-10-20。":
        "Enter a start or end time, for example 2026-10-20.",
    "开始时间晚于结束时间。": "The start time is later than the end time.",
    "不是目录：{root}": "Not a directory: {root}",
    "先在列表里选中一条会话。": "Select a session in the list first.",
    "先只选一条会话。": "Select exactly one session first.",
    "输出路径": "Output path", "导出": "Export", "导出完成": "Export complete",
    "导出失败": "Export failed", "扫描失败": "Scan failed",
    "删除目录": "Delete directory", "新建目录": "New directory",
    "改名": "Rename", "放入目录": "Add to directory",
    "移出目录": "Remove from directory", "3D + 视频": "3D + video",
    "打开会话文件夹": "Open session folder",
    "编辑名称/备注": "Edit name/notes",
    "按时间选择": "Select by time", "设为起点": "Set as start",
    "选到此处": "Select up to here",
    "数据目录": "Data directory",
    "基本设置（常用）": "Basic settings (common)",
    "高级设置（精度 / 排障）": "Advanced settings (precision / troubleshooting)",
    "高级（仅单目实时 / 离线视频）":
        "Advanced (live monocular / offline video only)",
    "点选双目球心": "Pick stereo ball centres",
    "点选单目球心": "Pick mono ball centre",
    "左路": "Left view", "右路": "Right view",
    "左：还没点": "Left: not picked yet",
    "等待点击": "Waiting for a click",
    "应用半径": "Apply radius",
    "约 Z = —（还没点球边）": "approx. Z = — (ball edge not picked yet)",
    "约 Z = —（{why}）": "approx. Z = — ({why})",
    "（无时间）": "(no time)",
    "相机 {camera}": "Camera {camera}",
    "{n} 帧": "{n} frames",
    "已录，未检测": "Recorded, not detected",
    "已检测": "Detected",
    "未录制": "Not recorded", "坏会话": "Bad session",
    "还没有当前会话：按「录制视频」会自动新建一个目录；要接着看以前录的，点「选择…」挑一段。":
        "No current session yet: Record video creates a directory automatically; "
        "to continue an old recording, click Select… and choose one.",
    "当前会话 {id} 有问题：{error}":
        "Current session {id} has a problem: {error}",
    "当前会话 {id}：目录已就绪，还没录到视频（录制会写 clip.mkv）":
        "Current session {id}: the directory is ready, but no video yet "
        "(recording writes clip.mkv)",
    "当前会话 {summary}；结果在 derived/，重新检测会覆盖同名文件":
        "Current session {summary}; results are in derived/ and a new run "
        "overwrites files with the same name",
    "当前会话 {summary}；点「开始识别」（来源「离线」）开始检测（结果写进 derived/）":
        "Current session {summary}; click Start detection (source Offline) to "
        "process it (results go to derived/)",
    "吸附Hough圆心": "Snap to Hough centre",
    "在左图点球心，再在右图点球心；圆心=你点击的位置，需要时再点『吸附Hough圆心』；半径可微调。":
        "Click the ball centre in the left image, then in the right image. "
        "The centre is where you click; use Snap to Hough centre if needed; "
        "the radius can be fine-tuned.",
    "拍标定图用棋盘：A4 打印一张，在画面里上下左右都摆一摆，至少 8 个不同姿态（挤在中央会让畸变系数失真）。":
        "For calibration images, print an A4 checkerboard and move it around "
        "the frame: at least 8 different poses (keeping it in the centre "
        "distorts the distortion coefficients).",
    "内角点 = 棋盘格内部交叉点个数，不是格子数。手上那张纸写着 8×5 就填 8 和 5；方格边长按实际量。":
        "Inner corners = the number of internal checkerboard intersections, "
        "not squares. If the printed board says 8×5, enter 8 and 5; measure the "
        "square size with a ruler.",
    "替代方案用的是第②步填的球直径：同一颗球、同一个 D，两处同源，所以不叠加；但换了球一定要改第②步那一栏，否则 fx 会按旧球径算错（f = 2·r·Z/D，D 错多少，fx 就错多少）。":
        "The alternative uses the ball diameter from step 2: the same ball and "
        "the same D are shared, so the error does not add; but when you change "
        "balls you must update step 2, otherwise fx is computed from the old "
        "diameter (f = 2·r·Z/D, so a wrong D gives a wrong fx).",
    "球是镜面的（镀铬、反光）时：直接用 metal 自动检测（不用点选）；如果它漏检多、而球在画面里又很显眼，可以先录一段、再点「点选球心」——第一点球心、第二点球边（半径不靠自动估），之后「开始识别」用specular 跟踪。换会话存放目录的入口在「选择…」弹窗里。":
        "For a mirror-finish (chrome, reflective) ball, use the metal detector "
        "directly - no manual picking needed. If it misses many frames while the "
        "ball is clearly visible, record a clip and click Pick ball centre: first "
        "the centre, then the edge (the radius is not estimated automatically). "
        "Start detection then tracks it with specular. The session-folder picker "
        "is in Select….",
    "球种类决定检测方法：镜面金属球默认 metal（不用点选，自动检测；纯色背景走色差，有纹理的背景走「高光 + 环形边界」）；纯色塑料球 = color + 颜色预设，球色要和背景分得开；自定义 = 直接用注册表里的某个方法。":
        "Ball kind selects the detector: mirror metal ball defaults to metal "
        "(automatic, no picking; colour difference on plain backgrounds, "
        "highlight + circular boundary on textured ones); solid-color plastic "
        "ball = color plus a color preset, with the ball color distinct from the "
        "background; Custom = use a detector from the registry directly.",
    "选了镜面金属球但这段还没有「点选球心」：本次用 metal 自动检测，纯色背景更稳、有纹理的背景可能漏检；漏检多的话可以点一次球心改用 specular 跟踪":
        "Mirror metal ball selected but no ball centre picked for this clip: this "
        "run uses the metal auto-detector. Plain backgrounds are more reliable; "
        "textured backgrounds may miss. If it misses often, pick the centre once "
        "to switch to specular tracking.",
    "镜面金属球有两个检测器：metal 自动检测（不用点选，纯色背景走色差、有纹理的背景走「高光 + 环形边界」，不一定每帧都出）；specular 要先用「点选球心」点一次，跟得更稳但不是全自动。":
        "A mirror metal ball has two detectors: metal runs automatically (no "
        "picking; colour difference on plain backgrounds, highlight + circular "
        "boundary on textured ones; not guaranteed on every frame), while "
        "specular needs one Pick ball centre first - it tracks more steadily but "
        "is not fully automatic.",
    "「离线」处理当前会话的录像：结果写进 derived/，跑完「看 3D」才会亮；「实时」直接开相机，不落盘，也没有 3D 结果（单目三维靠球径先验，需要落盘的轨迹）。":
        "Offline processes the current session's recording: results go to "
        "derived/ and View 3D enables when done. Live opens the camera directly, "
        "saves nothing, and has no 3D result (monocular 3D needs a saved track "
        "and the ball-diameter prior).",
    "实时模式：点「开始实时识别」直接开相机检测与预测（不走离线录制）；画面窗口内按 v 可录标注视频、按 c 切检测器、按 q 退出。":
        "Live mode: click Start live detection to open the camera and run "
        "detection and prediction directly (no offline recording first). In the "
        "video window press v to record an annotated clip, c to switch detector, "
        "and q to quit.",
    "实时：选「实时（相机）」后直接点「开始实时识别」（不先走离线录制）；离线：选「离线（当前会话）」先「录制视频」存进会话目录，再点「开始识别」写进 derived/。没有内参时焦距按 60° 视场估算，那种结果只能看趋势。":
        "Live: choose Live (camera) and click Start live detection directly (no "
        "offline recording first); Offline: choose Offline (current session), "
        "click Record video to save a session directory, then click Start "
        "detection to write into derived/. Without intrinsics, focal length is "
        "estimated from a 60° field of view and those results only show trends.",
    # 2026-11-24 自动绑定功能（基线代码已有、词典漏登记的 9 条）：
    # 英文模式下按钮/状态条全是中文，渲染级判据实测抓到，补整句译文。
    "自动绑定左右": "Auto-bind left / right",
    "画面是左": "This feed is left",
    "画面是右": "This feed is right",
    "自动绑定正在运行，请稍候…": "Auto-bind is running, please wait…",
    "还没拿到实时画面，不能确认采集索引；等画面出来后再点":
        "No live frame yet — cannot confirm the capture index. "
        "Click again once the feed appears",
    "正在自动绑定左右相机并实测采集索引（请稍候，约 10–30 秒）…":
        "Auto-binding left/right cameras and measuring capture indices "
        "(please wait, about 10–30 s)…",
    "自动绑定未完成：{err}": "Auto-bind did not finish: {err}",
    "自动绑定完成：left=采集#{l}，right=采集#{r}":
        "Auto-bind complete: left=capture #{l}, right=capture #{r}",
    "已实测确认 {role} 采集索引 = #{index}（写入 {path}）":
        "Confirmed {role} capture index = #{index} (saved to {path})",

    # ---- 2026-11-24 大角度双目全链路与工具台补充文案 ----
    "① 拍 A 板：正对相机 1（板放稳不动，满 5 张自动收工）":
        "1. Capture Board A: facing camera 1 (keep still; finishes after 5 steady shots)",
    "① 拍左路多姿态内参图（板随便挪，四角+中央各多拍几张）":
        "1. Capture left multi-pose intrinsics (move across corners & center)",
    "② 拍右路多姿态内参图（板随便挪，四角+中央各多拍几张）":
        "2. Capture right multi-pose intrinsics (move across corners & center)",
    "② 绕中轴转 90°，拍 B 板：正对相机 2（满 5 张自动收工）":
        "2. Rotate 90° around mid-axis, capture Board B: facing camera 2 (5 steady shots)",
    "④同框相机": "Pair camera (4)",
    "⑧ 复检双目标定（检查装置是否被碰动）":
        "8. Verify stereo calibration (check if rig moved)",
    "⑦ 复检双目标定（检查装置是否被碰动）":
        "7. Verify stereo calibration (check if rig moved)",
    "点按钮后台跑，进度在右下角「任务日志」；产物路径写在各卡片的说明里":
        "Tasks run in the background. Track progress in Task log; each card shows where to find its output.",
    "「拍地面棋盘图」已经在跑了 —— 请先在已开的取景窗内完成拍摄":
        "Capture floor board image is already running — finish capture in the open preview window",
    "两步正对图都拍完了。点「检查链式输入」，再点「开始标定」":
        "Both facing poses captured. Click Check chain inputs, then Start calibration",
    "内参文件/目录": "Intrinsics file/dir",
    "切换": "Switch",
    "双目使用一段时间后，用同一块棋盘拍几帧检验极线误差是否漂移；零共视 ~90° 装置若两路无法同时见板，会给出重拍参考对重标的说明。":
        "After extended use, capture a few frames of the same checkerboard to verify epipolar drift; "
        "for zero-overlap ~90° rigs that cannot share a board view, guidance is shown to reshoot reference pairs.",
    "固定主点（少姿态防漂）": "Fix principal point (prevent drift with fewer poses)",
    "广角镜头（8 参数畸变）": "Wide-angle lens (8-param distortion)",
    "固定主点（图像中心）": "Fix principal point (image center)",
    "复检标定": "Verify calibration",
    "大角度/链式标定不做固有视场裁剪（两路保留完整原始画面）":
        "Angled / chained calibration does not apply FOV cropping (keeps full raw frames on both views)",
    "大角度检查未通过：请确保两路分辨率一致，且检查时棋盘轮流出现在左、右两路视野内（详情看运行日志）":
        "Angled rig check failed: ensure both cameras match resolution and show the checkerboard to left then right in turn (see run log)",
    "大角度装置检查通过：两路分辨率一致且都能单独看清棋盘（日志里有推荐的标定方法）":
        "Angled rig check passed: matching resolution and clear board detection on both views (see run log for method advice)",
    "广角8参数畸变": "Wide-angle 8-param distortion",
    "开始复检": "Start verification",
    "开始重拍选中步": "Reshoot selected step",
    "当前会话没有可恢复的回收批次": "No recoverable trash batches for the current session",
    "恢复旧图": "Restore old images",
    "恢复该批": "Restore batch",
    "打开目录": "Open folder",
    "拍双路内参…": "Capture dual intrinsics…",
    "标定复检结束（详情见运行日志）": "Calibration verification finished (see run log for details)",
    "标定复检被中断了（未完成采样）": "Calibration verification was aborted before collecting enough samples",
    "档案已记录 FOV（裁 {side}{size_txt}）；不勾 = 按原始画面标定":
        "Profile has recorded FOV (crop {side}{size_txt}); uncheck to calibrate on raw frames",
    "检查中轴 90° 正对参考图（左 A 板 / 右 B 板是否静止且完整）…":
        "Checking mid-axis 90° facing reference images (Board A left / Board B right stationary & complete)…",
    "正在复检当前标定（会打开取景窗，举棋盘采集样本，按 q 可提前结束）…":
        "Verifying current calibration (preview window opening; hold checkerboard in view, press q to finish early)…",
    "没有拍下地面棋盘图（请看底部日志确认相机或棋盘是否完整入画）":
        "Failed to capture floor checkerboard image (check run log for camera or board detection)",
    "用左相机拍一张…": "Capture with left camera…",
    "结果写入底部任务日志": "Results are written to the bottom task log",
    "还没有当前标定文件，请先完成第 ② 步「开始标定」":
        "No calibration file yet — complete Step 2 Start calibration first",
    "选一步重拍：该步旧图不删除，会移到 outputs/_trash/ 下的批次。下方可直接切换历史会话、在资源管理器中删掉个别糊图，或恢复之前被移走的旧图批次。":
        "Choose a step to reshoot: existing images are moved safely to a batch under outputs/_trash/ rather than deleted. "
        "Below you can also switch past sessions, open the folder in Explorer to prune blurry frames, or restore a previous trash batch.",
    "选择标定文件（留空 = 当前装置档案）":
        "Select calibration file (leave blank = active rig profile)",
    "选目录…": "Select folder…",
    "链式输入自检已中止": "Chain input check was aborted",
    "链式输入自检通过，但有警告（请在底部日志查看坏帧/数量提示）":
        "Chain input check passed with warnings (see bottom run log for frame quality/count hints)",
    "链式输入自检通过，可以点「开始标定」":
        "Chain input check passed — ready to click Start calibration",
    # 2026-11-25 全窗口渲染审计抓到的参数标签（_param_row 的标题/标签元组，
    # 提取器原先漏扫，英文界面仍是中文；i18n_extract 已登记该调用）。
    "复检参数": "Verification parameters",
    "采样帧数": "Sample frames",
    "容差 px": "Tolerance px",
    "棋盘（内角点）": "Chessboard (inner corners)",
    "列数": "Columns",
    "行数": "Rows",
    "边长 mm": "Square size mm",
    "训练参数": "Training parameters",
    "尺寸": "Size",
    "批大小": "Batch size",
    "轮数": "Epochs",
    # 2026-11-25 交互式操作审计抓到：这些文案只在"点了按钮之后"才创建的
    # 子窗口/异步填入的树值里，静态扫描与建窗扫描都看不见。
    "任意装置": "Any rig",
    "历史会话 · 单目": "Session history · monocular",
    "（无标签）": "(no label)",
    "旧扁平层": "old flat layout",
    "这里列出 {root} 下的每一个目录。「已录，未检测」表示视频在、还没跑过离线检测；坏目录（红字）是元数据读不了的，可以先移进回收站再看要不要恢复。":
        "Lists every directory under {root}. 'Recorded, not detected' means the "
        "video is there but offline detection has not run; bad directories "
        "(in red) have unreadable metadata — you can move them to the trash "
        "first and decide later whether to restore them.",
    "这里列出全部双目会话（新布局 data/stereo/<模式>/<时间戳>、旧扁平层 data/stereo/<时间戳>、以及 data/sessions 都认）。工作台不管你用哪套装置，所以不做过滤。":
        "Lists all stereo sessions (new layout data/stereo/<mode>/<timestamp>, "
        "old flat layout data/stereo/<timestamp>, and data/sessions are all "
        "recognised). The workbench is rig-agnostic, so nothing is filtered.",
    "这里只列「{mode}」的会话：新布局在 data/stereo/{slug}/ 下；旧扁平层的会话按 session.json 的 stereo_mode 归位。未记录的默认不显示 —— 它不是「可能匹配」，是「不知道」，用错几何解算会得到系统性错的深度且不报错。":
        "Lists only '{mode}' sessions: new layout lives under data/stereo/{slug}/; "
        "sessions in the old flat layout are filed by the stereo_mode in "
        "session.json. Unrecorded ones are hidden by default — that is not "
        "'possibly matching' but 'unknown', and using the wrong geometry yields "
        "systematically wrong depth without any error.",
    # 2026-11-25 第二批：修掉提取器把 `{` 前缀当格式串跳过的盲区后，
    # 这 26 条以占位符开头的 tf 模板才现形——全是操作后才出现的动态状态句。
    "{base}｜未开相机验证": "{base} | not verified with the camera open",
    "{base}｜设备还没枚举到": "{base} | no devices enumerated yet",
    "{base}｜这台当前不在线，换「#编号」那个选项或重新 pin":
        "{base} | this device is offline — pick the '#index' option or re-pin it",
    "{cam}（按实测采集索引，不依赖角色绑定）｜未开相机验证":
        "{cam} (by measured capture index, not role binding) | not verified with the camera open",
    "{cam}（读 config/cameras.json 失败）": "{cam} (failed to read config/cameras.json)",
    "{head}，但实测夹角 {angle:.1f}° 已不算平行":
        "{head}, but the measured angle {angle:.1f}° is no longer parallel",
    "{name} 没有 FOV 记录，正在用第 30 帧现场量…（若这段录像已裁剪，会被拒绝而不是给假值）":
        "{name} has no FOV record — measuring from frame 30 now "
        "(a cropped recording will be rejected rather than yielding a fake value)",
    "{name} 里没有 FOV 记录（旧标定 / --skip-fov / 估计降级成 null）。改用「从会话量一次…」。":
        "{name} has no FOV record (old calibration / --skip-fov / estimate "
        "degraded to null). Use 'Measure from a session…' instead.",
    "{name} 里没有右路视频（right.mkv/.mp4/.avi）":
        "{name} has no right video (right.mkv/.mp4/.avi)",
    "{name} 里没有左路视频（left.mkv/.mp4/.avi）—— 这里要的是双目会话目录（data/stereo/<时间戳>）":
        "{name} has no left video (left.mkv/.mp4/.avi) — a stereo session directory "
        "is required (data/stereo/<timestamp>)",
    "{n} 个月前": "{n} months ago",
    "{n} 天前": "{n} days ago",
    "{n} 帧": "{n} frames",
    "{n} 年前": "{n} years ago",
    "{role}={label} 一致": "{role}={label} consistent",
    "{role}={label} 不在线/身份变了": "{role}={label} offline or identity changed",
    "{role}={label} 采集索引未实测": "{role}={label} capture index not measured",
    "{role}：未固定": "{role}: not pinned",
    "{role}：未固定（启动时自动挑）": "{role}: not pinned (auto-picked at startup)",
    "{secs} 秒": "{secs} s",
    "{sessions} 个会话 / {files} 个文件 / {size}":
        "{sessions} sessions / {files} files / {size}",
    "{stage} 已等 {secs} 秒": "{stage} has waited {secs} s",
    "{v} 未绑定": "{v} not bound",
    "{v}（{label}）GenTL 不在线": "{v} ({label}) GenTL offline",
    "{v}（{label}）缺少 serial": "{v} ({label}) missing serial",
    "{v}（{label}）采集索引未实测": "{v} ({label}) capture index not measured",
    "写应用开关失败：{err}": "Failed to write the apply switch: {err}",
    "写档案失败：{err}": "Failed to write the profile: {err}",
    "清除失败：{err}": "Failed to clear: {err}",
    "已从 {name} 读入并写进档案": "Read from {name} and saved to the profile",
    "正在运行（{n}）": "Running ({n})",
    "3D 查看器 {id}": "3D viewer {id}",
    # 2026-11-26 启动模式选择窗 / 开发者提示清单。
    "选择运行模式": "Select run mode",
    "本次启动用哪个模式？": "Which mode should this launch use?",
    "开发者模式": "Developer mode",
    "用户模式": "User mode",
    "开发者模式会在启动时检查未纳入多语言系统的中文，并把清单显示给你；"
    "用户模式只显示正常界面。":
        "Developer mode checks for UI text missing from the localization "
        "system at startup and shows you the list; user mode just shows the "
        "normal interface.",
    "关闭窗口 = 沿用上次选择（默认用户模式）":
        "Closing the window = keep the previous choice (user mode by default)",
    "开发者提示：中文未纳入多语言系统":
        "Developer notice: unregistered Chinese text",
    "扫描到 {n} 处界面中文未纳入多语言系统：":
        "Found {n} UI strings not registered in the localization system:",
    "还有 {n} 处未显示；运行 run.bat i18n-guard 查看全部。":
        "{n} more not shown; run run.bat i18n-guard to see all.",

    # ---- 开发者模式自检 / 诊断（2026-11-28）----
    # 用户报"开发者模式校验只支持英文不支持中文"后，run_policy 的标签
    # 全部改回中文原文 + i18n；这里是整句英文译文。
    "开发者自检报告": "Developer startup report",
    "开发者诊断": "Developer diagnostics",
    "开发者回调异常": "Developer callback exception",
    "开发诊断": "Dev diagnostics",
    "平台": "Platform",
    "规范自查输出": "Standards output",
    "自检错误": "Check errors",
    "多语言门禁：{n} 处": "i18n guard: {n} finding(s)",
    "规范自查：{result}": "Standards check: {result}",
    "会话日志：{path}": "Session log: {path}",
    "日志：{path}": "Log: {path}",
    "运行多语言门禁": "Run i18n guard",
    "运行规范自查": "Run standards",
    "打开日志目录": "Open log folder",
    "开发者诊断：运行一项检查，或打开日志目录。":
        "Developer diagnostics. Run a check or open the log folder.",
    "所有界面中文都已纳入多语言系统。":
        "All UI strings are registered in the localization system.",
    "多语言门禁运行失败：{err}": "i18n guard failed: {err}",
    "规范自查退出码 {rc}": "Standards check exit code {rc}",
    "规范自查运行失败：{err}": "Standards check failed: {err}",
    "规范自查运行中……（约 1～2 分钟）":
        "Standards check running... (about 1-2 minutes)",
    "已打开 {path}": "Opened {path}",
    "无法打开日志目录：{err}": "Cannot open the log folder: {err}",
    "[DEV] 启动自检：多语言门禁 {n} 处，规范自查 {result}":
        "[DEV] Startup checks: i18n guard {n} finding(s), standards {result}",

    # ---- Electron 工作台入口（2026-11-28）----
    "Electron 工作台（实验）": "Electron workspace (experimental)",
    "Electron 工作台还没装依赖：先在命令行运行一次 run.bat electron。":
        "The Electron workspace dependencies are not installed yet: "
        "run `run.bat electron` once.",
    "Electron 工作台已启动（实验）：任务栏里找 SphereMotion。":
        "Electron workspace started (experimental): look for SphereMotion "
        "in the taskbar.",
    "Electron 工作台启动失败：{err}": "Could not start the Electron workspace: {err}",

    # ---- 按钮点击后的即时反馈（2026-11-28 修"点了卡死"）----
    "正在检查界面中文是否都已登记……":
        "Checking whether every Chinese UI string is registered…",
    "上一次检查还没结束，请稍候。":
        "The previous check is still running, please wait.",
    "正在打开 Electron 工作台……": "Opening the Electron workspace…",
    "上一次操作还在进行，请稍候。":
        "The previous operation is still running, please wait.",
    "上一次清理还在进行，请稍候。":
        "The previous cleanup is still running, please wait.",
    "上一次清理还没结束，请等它跑完":
        "The previous cleanup has not finished yet, please wait.",
    "正在移到回收站…": "Moving to the recycle bin…",
    # ---- 任务管理器：外部任务历史（2026-11-28）----
    "已停止": "Stopped",
    "返回码 {n}": "Exit code {n}",
    "自动绑定左右相机": "Auto-bind left/right cameras",
    "自动绑定超时（120 秒）": "Auto-bind timed out (120 s)",
    # data_manager 注册到跨进程账本的固定任务名：英文界面下任务表要跟着翻。
    "3D 查看器（数据管理打开）": "3D viewer (opened from Data Manager)",
    # ---- 待办清单入口（2026-11-28：交付包不含 docs/，要给明确位置）----
    "打开待办清单": "Open the backlog",
    "无法打开待办清单：{err}": "Could not open the backlog: {err}",
    "本安装包不含待办清单（docs/待办清单.md）：它是开发期台账，只随源码仓库分发。拿到源码后它在仓库根目录的 docs/ 下。":
        "This package does not include the development backlog: it is a ledger "
        "shipped only with the source repository, under docs/ at the repo root.",

    # ---- 相机预览空状态（2026-11-28：右侧一开始是空白画布，看着像"没有预览"）----
    "还没有打开任何预览": "No preview is open yet",
    "在左边选中一台相机，点下面的「预览这台」；想一次看全部外接就点「预览全部外接」。":
        "Select a camera on the left, then click \u201cPreview this one\u201d below; "
        "to see every external camera at once, click \u201cPreview all external\u201d.",

    # ---- 操作级审计残留（2026-12-02，B-246）：点了按钮才出现的文案 ----
    # ① ③「开始录制 / 实时 3D」的灰置原因（`_sync_record_enabled`）。
    # 以前这里直接 `configure(text="开始录制（…）")` 写中文，而那次写入不走
    # `apply()`，英文模式永远停在中文。
    "先确认相机": "fix the camera binding first",
    "先解决标定": "fix the calibration first",
    "先看状态条": "check the status bar first",
    "开始录制（{short}）": "Start recording ({short})",
    "实时 3D（{short}）": "Live 3D ({short})",
    # 实时保存会话（2026-12-13 审计卡 1）：按钮默认行为、一次性开关与状态条策略。
    "实时 3D（默认存会话）": "Live 3D (saves a session by default)",
    "本次不保存会话": "Do not save a session this run",
    "☐ 本次不保存会话": "☐ Do not save a session this run",
    "☑ 本次不保存会话": "☑ Do not save a session this run",
    "本次不保存会话（只看不存，数据管理里不会出现）":
        "This run will not save a session (view only; nothing appears in Data Management)",
    "本次会保存会话（退出时写入 data/stereo；三维点不足 30 不落盘）":
        "This run will save a session (written under data/stereo on exit; "
        "skipped when fewer than 30 3D points)",
    "已启动双目实时三维检测（{policy}）；按键与指标说明在画面顶栏和「操作说明」":
        "Started live stereo 3D detection ({policy}); key and metric help is in the "
        "window's top bar and Help",
    "实时会保存会话吗": "Does live mode save a session?",
    "在「平行双目」或「大角度双目」窗口的**第③步**点「实时 3D（默认存会话）」。\n它属于这套装置，所以不放在门厅：实时和离线是同一套装置的两种处理方式。\n\n它**默认会把这次运行存成一个会话**（退出时写入 data/stereo/<模式>/<时间戳>/，三维点不足 30 个不落盘）；只想看、不想在数据管理里留条目，就勾旁边的「本次不保存会话」，启动后状态条会写明这次的保存策略。\n\n用的是**当前激活装置档案的标定**：档案切到哪套，就跑哪套几何。\n平行装置走校正后的视差；大角度装置走原始像素 + 基础矩阵，两者都按标定自动选，没有模式开关 —— 有开关就能和标定写反，用错几何还自以为选对了。\n\n窗口里左边是左相机、中间是右相机，**最右一列是三维小窗**（不再叠在画面上）。":
        'Click "Live 3D (saves a session by default)" in **Step ③** of the '
        '"Parallel Binocular" or "Wide-angle Binocular" window.\n'
        "It belongs to this rig, so it is not in the foyer: live and offline are two "
        "ways of processing the same rig.\n\n"
        "It **saves this run as a session by default** (on exit under "
        "data/stereo/<mode>/<timestamp>/; skipped when fewer than 30 3D points). "
        "To look without leaving an entry in Data Management, tick "
        '"Do not save a session this run"; the status bar then states the save policy.\n\n'
        "It uses the calibration of the **currently active rig profile**: whichever "
        "rig is active, that geometry runs.\n"
        "The parallel rig uses corrected disparity; the wide-angle rig uses raw pixels "
        "plus the fundamental matrix. Both are chosen automatically from the "
        "calibration; there is no mode switch - a switch could disagree with the "
        "calibration and make you think you chose the right geometry while using the wrong one.\n\n"
        "In the window, left is the left camera, middle is the right camera, and the "
        "**rightmost column is the 3D inset** (no longer overlaid on the image).",
    "会——**默认就保存**。退出时写 data/stereo/<模式>/<时间戳>/（session.json、derived/ 里的轨迹与可视化；三维点不足 30 个时不落盘），之后能在数据管理里找到、能离线复算。\n只想看一眼、不留条目，就在第③步勾**「本次不保存会话」**：勾上后不写会话，启动时状态条也会写明「本次不保存会话」。\n窗口里按 v 录的是**标注后的并排画面**（mp4，属于 outputs/videos，不是会话）；按 b 同时写检测画面与原始左右两路：\n  · 保存会话时，原始两路写进本次会话目录，退出后能离线重跑；\n  · 勾了「本次不保存会话」时，原始两路仍写到 outputs/videos，**不丢**，但不关联会话、不能离线重跑。\n  原始两路是 1920x1080，每帧多两次编码，录制期间帧率会明显下降——只在需要留证时用。":
        "Yes - **it saves by default**. On exit it writes "
        "data/stereo/<mode>/<timestamp>/ (session.json plus the trajectory and "
        "visualization under derived/; skipped when fewer than 30 3D points), so you "
        "can find it in Data Management and rerun it offline.\n"
        "To just look without leaving an entry, tick **\"Do not save a session this "
        "run\"** in Step ③: nothing is written as a session, and the status bar states "
        "\"this run will not save a session\".\n"
        "Pressing v records the **annotated side-by-side frames** (mp4, under "
        "outputs/videos, not a session); pressing b also writes the original left and "
        "right frames:\n"
        "  - With session saving on, the raw pair goes into this session's directory "
        "and can be rerun offline.\n"
        "  - With \"do not save a session this run\" ticked, the raw pair still goes to "
        "outputs/videos and is **not discarded**, but it is not linked to a session and "
        "cannot be rerun offline.\n"
        "  The raw pair is 1920x1080; two extra encodes per frame noticeably lower the "
        "frame rate - use it only when you need the evidence.",

    # ② SessionPicker 的统计/过滤提示与选中说明（运行时拼的段数/装置/位置）。
    "还没有「{area}」的会话。本窗口只列这套装置的会话 —— 另一种装置录的、或没记录装置模式的会话都不在这里":
        "No '{area}' sessions yet. This window lists only that rig's sessions — "
        "sessions recorded with the other rig, or with no recorded rig mode, "
        "are not listed here",
    "还没有「{area}」的会话。本窗口只列这套装置的会话 —— 另一种装置录的、或没记录装置模式的会话都不在这里（共 {hidden} 段被隐藏：勾上面的复选框就能看到，再选中它们点「改装置模式…」归位）":
        "No '{area}' sessions yet. This window lists only that rig's sessions — "
        "sessions recorded with the other rig, or with no recorded rig mode, "
        "are not listed here ({hidden} hidden: tick the checkbox above to see "
        "them, then select them and click 'Change rig mode…' to file them)",
    "另有 {hidden} 段不是本装置的会话被隐藏（勾上面的复选框可以看到；它们要么是另一种装置录的，要么没记录装置模式）":
        "{hidden} sessions from another rig are hidden (tick the checkbox above "
        "to see them; they were either recorded with the other rig or have no "
        "recorded rig mode)",
    "记录是 {rec}，却摆在 {lay}/ 分区里 —— 位置与记录不符，点「改装置模式…」可修正":
        "Recorded as {rec} but sitting in the {lay}/ area — position and record "
        "disagree; click 'Change rig mode…' to fix it",
    "记录是 {rec}，但还在旧扁平目录（data/stereo/ 下没分区）—— 点「改装置模式…」可搬进分区":
        "Recorded as {rec} but still in the old flat layout (no rig area under "
        "data/stereo/) — click 'Change rig mode…' to move it into one",
    "装置：{rec}　位置：{lay}/": "Rig: {rec}  ·  location: {lay}/",
    # ③ 「正在打开 3D 查看器」的整句：以前拆成"模板 + 另一段 f-string"，
    # dynamic() 只命得中前缀模板，后缀（窗口内「数据源」…）原样留中文。
    "正在打开 3D 查看器：{name}（窗口内「数据源」可换任意会话）":
        "Opening 3D viewer: {name} (use Data Source in the window to switch sessions)",
    # ④ 「强制通过标定」二次确认弹窗：正文是 head + 多段拼出来的长句，
    # messagebox 的整句补丁命不中，只能逐段登记。
    "强制通过标定？": "Force this calibration through?",
    "当前正式标定路径：{path}；本次判定 rot_max_deg={rot}° / trans_max_mm={trans} mm；会先把旧标定备份到同目录（_before_force_时间戳，.npz/.json 两份）再写入。":
        "Formal calibration path: {path}; this run judged rot_max_deg={rot}° / "
        "trans_max_mm={trans} mm; the old calibration is backed up into the "
        "same folder first (_before_force_<timestamp>, both .npz and .json) "
        "before writing.",
    "这一路会把标定结果写入上述正式标定路径；不加 --force-save 时，质量差的产物只会另存为旁路文件，激活装置档案绝不改动。":
        "This path writes the calibration result to the formal path above; "
        "without --force-save a poor-quality result is only saved as a side "
        "file and the active rig profile is never modified.",
    "产物会被标为不可用（quality.forced_unusable=True），下游录制会拒绝使用它；verdict 写明「仅链路测试，不得用于数据结论」。":
        "The result is marked unusable (quality.forced_unusable=True) and "
        "downstream recording refuses it; the verdict says 'link test only, "
        "not for data conclusions'.",
    "只用于验证标定链路跑不跑得通，不得用于数据结论。仍要继续吗？":
        "Use it only to verify that the calibration chain runs; it must not be "
        "used for data conclusions. Continue anyway?",
    "已取消：按默认旁路处理（不加 --force-save，质量差时另存旁路、不覆盖正式标定）；要普通标定请点「开始标定」":
        "Cancelled: falling back to the default side-file behaviour (no "
        "--force-save; a poor result is saved aside and the formal calibration "
        "is not overwritten). For a normal calibration click 'Start calibration'.",
    "仅测试录制？": "Test recording only?",
    "曝光 µs": "Exposure µs",
    "GenTL 相机缺少 serial，无法绑定": "GenTL camera has no serial and cannot be bound",
    "已绑定 {role} = GenTL 序列号 {serial}（写入 {path}）":
        "Bound {role} = GenTL serial {serial} (written to {path})",
    "已勾「高速档」，但当前标定是 {w}×{h}：请在②按高速档重新标定一次（预设的 {hw}×{hh} 会改变 image_size，旧内参直接录会按错深度）":
        "High-speed mode is checked, but the current calibration is {w}×{h}: "
        "recalibrate in step 2 with high-speed mode (the {hw}×{hh} preset changes "
        "image_size, so recording with old intrinsics gives wrong depth)",
    "当前标定是高速档 {hw}×{hh}：先勾上「高速档（须按该档重标）」再录制/实时，或按目标采集档重新标定":
        "The current calibration is high-speed {hw}×{hh}: check High-speed mode "
        "before recording/live 3D, or recalibrate at your target capture mode",
    "高速档：按预设 ROI / 帧率 / 曝光拍图（须用同一档重新标定）":
        "High-speed mode: capturing with preset ROI / FPS / exposure "
        "(must recalibrate at this mode)",
    "（高速档优先：界面填的宽/高/fps 本次不采用）":
        " (high-speed preset takes precedence; manual width/height/fps ignored)",
    "正在打开 {id}（工业相机按 serial 介入，能力参数直选）。":
        "Opening {id} (industrial camera opens by serial, capabilities read directly).",
    "{id} 已经在预览了；要重开先点卡片上的「重试这一路」":
        "{id} is already previewing; click Retry this feed on the card to reopen",
    "{id} 出图了（{w}×{h} @ {fps:.1f} fps）":
        "{id} is streaming ({w}×{h} @ {fps:.1f} fps)",
    "⚠ {id} 有设置没生效：{items}（点「重试这一路」可再看一次）":
        "⚠ {id} rejected settings: {items} (click Retry this feed to check again)",
    "已按 serial 把 {id} 绑成 {role}（工业相机不用采集索引）":
        "Bound {id} as {role} by serial (industrial cameras do not use capture_index)",
    "这台 GenTL 相机没有 OpenCV 采集索引，不能确认「采集索引」；请点卡片上的「画面是左」/「画面是右」按 serial 绑定":
        "This GenTL camera has no OpenCV capture_index; click This feed is left/right "
        "on the preview card to bind by serial",
    "工业相机排查：① 关掉 MVS / Hikrobot 客户端（同一台相机只能被一个客户端独占）与其它正在采集它的程序；② 确认 USB3 线缆直连、驱动已装（MVS 里能看到这台相机）；③ 对一下当前枚举到的在线 serial 与绑定的 serial 是否一致（换线/换口不会改 serial，换相机才会）；④ 仍不行跑 run.bat doctor，或在「相机设备」里重拍一张看看是不是相机本身没出图。":
        "Industrial camera checklist: (1) Close MVS / Hikrobot client (exclusive access) "
        "and any other capture process; (2) Confirm direct USB3 connection and MVS driver "
        "(camera visible in MVS); (3) Verify the online serial matches the bound serial; "
        "(4) If it still fails, run run.bat doctor.",
    "当前枚举到的在线工业相机：{list}": "Online industrial cameras enumerated: {list}",
    "当前一台工业相机都没枚举到（先查 USB3 线与 MVS 服务）":
        "No industrial cameras enumerated (check USB3 cable and MVS service first)",
    "当前标定文件仅含内参（外参为占位值），不能直接录制或三维重建；请先完成双目外参标定":
        "Current calibration contains intrinsics only (extrinsics are placeholders) "
        "and cannot be used for recording or 3D reconstruction; run stereo extrinsics calibration first",
    "（单目内参：{name}，{when}，camera={cam}）":
        " (mono intrinsics: {name}, {when}, camera={cam})",
    "加载其他内参文件…": "Load other intrinsics…",
    "选择单目内参文件（JSON）": "Select mono intrinsics file (JSON)",
    "加载单目内参失败：{exc}": "Failed to load mono intrinsics: {exc}",
    "已加载单目内参 {name}（{size}，fx={fx:.1f} px）":
        "Loaded mono intrinsics {name} ({size}, fx={fx:.1f} px)",
    "当前为普通权限（工业相机建议以管理员重启）":
        "Running with standard privileges (restart as administrator recommended for industrial cameras)",
    "已请求以管理员权限重启，本窗口即将退出":
        "Administrator restart requested; this window will close shortly",
    "管理员重启未执行：{reason}":
        "Administrator restart was not executed: {reason}",
    "管理员重启": "Restart as Admin",
    "画面是主": "Feed is Main",
    "角色「{role}」的采集索引尚未实测：请点「换相机…」预览出画面后点「画面是主」，或直接选择「#编号」相机":
        "Role '{role}' has no verified capture_index yet: open 'Cameras…', preview the feed and click 'Feed is Main', or pick a '#N' device directly",

    # ---- 2026-12-05 中轴 90° 手动采集对话框与最终核对 ----
    "中轴90°手动采集": "Mid-axis 90° manual capture",
    "中轴90°采集任务还在运行，等它结束再打开对话框":
        "The mid-axis 90° capture task is still running; wait for it to finish before opening the dialog",
    "每段在取景窗里按空格拍 1 张；两段互不自动推进。":
        "Press Space in the preview window to take one shot per stage; the two stages do not advance automatically.",
    "深度 Z：该段左/右相机光心到板中心的距离（mm，不是板移动量），可留空。":
        "Depth Z: distance from this stage's left/right camera optical centre to the board centre (mm, not the board's travel); may be left blank.",
    "{who}相机光心→板中心深度 Z_{letter} mm（可空）":
        "{who} camera centre → board centre depth Z_{letter} mm (optional)",
    "最终核对（写入本次会话，随后开始标定）":
        "Final verification (writes to this session, then starts calibration)",
    "旋转角 °（允许 -90）": "Rotation angle ° (-90 allowed)",
    "卷尺基线 mm（可留空）": "Tape-measure baseline mm (optional)",
    "基线留空将无法自动验证左右是否装反，请人工确认；旋转角偏离 90° 只提醒人工核对，不硬拦。":
        "If the baseline is left blank, left/right swapped mounting cannot be verified automatically—confirm it manually. A rotation angle off 90° only triggers a manual check, never a hard block.",
    "核对并开始标定": "Verify and start calibration",
    "① 拍 A 板：正对相机 1（取景窗里按空格拍 1 张）":
        "1. Capture Board A: facing camera 1 (press Space in the preview window to take one shot)",
    "② 绕中轴转 90°，拍 B 板：正对相机 2（按空格拍 1 张）":
        "2. Rotate 90° around the mid-axis, capture Board B: facing camera 2 (press Space to take one shot)",
    "未开始": "Not started",
    "进行中…": "In progress…",
    "上次{state} · {n} 张": "Last {state} · {n} images",
    "已完成 · {n} 张": "Completed · {n} images",
    "已拍 {n} 张（未确认）": "Captured {n} images (unconfirmed)",
    "深度必须是数字": "Depth must be a number",
    "深度必须是正有限数": "Depth must be positive and finite",
    "准备失败：{exc}": "Preparation failed: {exc}",
    "拍完但记录失败": "Captured but failed to record",
    "没拍到图，已恢复旧图": "No image captured; old images restored",
    "没拍到图；{why}": "No image captured; {why}",
    "已中断，已恢复旧图": "Aborted; old images restored",
    "已中断；{why}": "Aborted; {why}",
    "失败（退出码 {code}），已恢复旧图": "Failed (exit code {code}); old images restored",
    "失败（退出码 {code}）；{why}": "Failed (exit code {code}); {why}",
    "启动失败，已恢复旧图": "Start failed; old images restored",
    "启动失败；{why}": "Start failed; {why}",
    "清理新图失败，旧批次未动，请人工处理":
        "Failed to clean up new images; the old batch is untouched—handle it manually",
    "恢复旧图失败（旧批次保留于 {batch}）":
        "Failed to restore old images (old batch kept at {batch})",
    "旧批次未能恢复": "The old batch could not be restored",
    "旧图未恢复（{why}）": "Old images not restored ({why})",
    "中轴只能是 x 或 y": "The mid-axis must be x or y",
    "旋转角必须是数字": "Rotation angle must be a number",
    "旋转角必须是有限非零数（允许 -90）":
        "Rotation angle must be a finite non-zero number (-90 allowed)",
    "基线必须是数字（或留空）": "Baseline must be a number (or left blank)",
    "基线必须是正有限数（或留空）":
        "Baseline must be positive and finite (or left blank)",
    "空": "empty",
    "{letter} 段尚未完成（status={status}），先拍完两段":
        "Stage {letter} is not finished (status={status}); capture both stages first",
    "{letter} 段尚未完成（status={status}）：先在「采集标定板图…」里拍完两段":
        "Stage {letter} is not finished (status={status}): capture both stages in 'Capture calibration frames…' first",
    "{letter} 段没有有效照片记录，先重拍该段":
        "Stage {letter} has no valid photo record; reshoot it first",
    "{letter} 段记录的照片缺失（如 {path}），先重拍该段":
        "Photos recorded for stage {letter} are missing (e.g. {path}); reshoot it first",
    "当前会话已被切换到别处，本次核对取消；请回到本会话所在采集再核对":
        "The current session was switched elsewhere, so this verification is cancelled; return to this session's capture and verify again",
    "写入几何到会话失败：{exc}": "Failed to write geometry into the session: {exc}",
    "已核对，正在开始标定…": "Verified; starting calibration…",
    "；旋转角偏离 90°，请人工核对装置":
        "; rotation angle deviates from 90°, check the rig manually",
    "；基线留空，无法自动验证左右是否装反，请人工确认":
        "; baseline left blank, left/right swapped mounting cannot be auto-verified, confirm manually",
    "{letter} 段深度无效：{why}": "Invalid depth for stage {letter}: {why}",
    "中轴90°采集任务还在运行，等它结束再标定":
        "The mid-axis 90° capture task is still running; wait for it to finish before calibrating",
    "写入 A/B 深度与几何到会话失败：{exc}":
        "Failed to write A/B depths and geometry into the session: {exc}",
    "拍完但记录失败，且未能恢复旧图":
        "Captured but failed to record, and could not restore old images",
    "拍完但记录失败，已恢复旧图":
        "Captured but failed to record; old images restored",
    "拍完但记录失败；{why}": "Captured but failed to record; {why}",
    # Stage 10：装置档案采集档提示改为"按硬件能力自动选共用档"（旧的写死
    # 1920×1080 / 2560 说法已被能力直读取代）；以及能力查询失败时的状态提示。
    "宽高要一起填；都留空 = 按硬件能力自动选共用档（无能力表时回落安全档；双路避免过高带宽）":
        "Fill width and height together; leave both blank = pick a shared profile from hardware capabilities "
        "(fall back to the safe profile when no capability table is available; avoid excessive bandwidth for two feeds)",
    "硬件能力查询不可用（可加 --probe 逐档真开实测）":
        "Hardware capability query unavailable (add --probe to measure each profile with a real stream)",
    "选择相机": "Choose camera",
    "重连相机": "Reconnect camera",
    "出图": "Frame ready",
    "失败": "Failed",
    "已停止": "Stopped",
    "强制采用标定结果…": "Adopt calibration result…",
    "中轴必须是 x/y/z/-x/-y/-z": "Axis must be x/y/z/-x/-y/-z",
    "强制采用标定结果？": "Adopt this calibration result?",
    "卷尺量两镜头中心距 mm": "Measured lens-center distance mm",
    "自动优先设备支持的格式；也可选择 mp4 / mkv / avi。":
        "Auto prefers a device-supported format; you can choose mp4, mkv, or avi.",
    "格式（自动优先设备；mp4/mkv/avi）": "Format (auto prefers device; mp4/mkv/avi)",
    "用户强制采用（原始告警已保留）": "User adopted (original warnings retained)",
    "就绪；当前标定由用户强制采用，原始质量告警已保留":
        "Ready; this calibration was adopted by the user, with original quality warnings retained",
    "（用户强制采用；原始质量告警已保留）":
        "(user adopted; original quality warnings retained)",
    "用户强制采用（已保留原始告警）": "User adopted (original warnings retained)",
    "质量未达自动门限时默认旁路保存；确认强制采用后写入正式标定路径，可直接用于录制与三维分析（保留原始告警供溯源）。":
        "Below the automatic quality threshold, results are saved aside by default. Confirm adoption to save to the formal path for recording and 3D analysis; original warnings remain.",
    "质量未达自动门限，可能使三维位置和轨迹偏离真实值。采用后标定可用于正式录制与三维分析，原始质量告警会保留。":
        "Quality is below the automatic threshold and may bias 3D positions and trajectories. Adoption enables production recording and analysis; original warnings remain.",
    "是否确认由你决定采用这份标定结果？": "Do you confirm adopting this calibration result?",
    # ---- 2026-12-14：控制台 / 工作台 / 帮助文档补全 ----
    "返回码 {code}": "Exit code {code}",
    "（未停干净）": " (not stopped cleanly)",
    "（{reason}）": " ({reason})",
    "用户停止": "Stopped by user",
    "◒ 匹配覆盖偏低": "◒ Low match coverage",
    "三维跑出来了，只是匹配帧覆盖偏低。④ 可以打开查看器看轨迹，但要复查：确认 ② 的球心选对、标定是否匹配，必要时重跑 ③。":
        "3D finished, though matched-frame coverage is low. Step 4 can open the viewer to inspect the track, "
        "but double-check the ball centres in step 2 and whether the calibration matches, and rerun step 3 if needed.",
    "左右采样帧率不同，按真实时间戳配对（左 {dur_left}s @ {fps_left} fps，右 {dur_right}s @ {fps_right} fps）":
        "Left and right sample rates differ; paired by real timestamps (left {dur_left}s @ {fps_left} fps, right {dur_right}s @ {fps_right} fps)",
    "匹配覆盖可能偏低（旧格式样本占比估算）：{n_matched}/{n_samples}（{pct:.1f}%，低于 {thresh:g}%），需复查":
        "Match coverage may be low (legacy sample-share estimate): {n_matched}/{n_samples} ({pct:.1f}%, below {thresh:g}%), needs review",
    "「方格边长」不能留空：请填写棋盘每格的实际边长（mm）后再开始":
        "\"Square size\" cannot be empty: enter the actual chessboard square size (mm) before starting",
    "「方格边长」必须是大于 0 的有限数（mm）：请填正确的实际边长后再开始":
        "\"Square size\" must be a finite number greater than 0 (mm): enter the actual square size before starting",
    "「方格边长」必须是数字：请填成棋盘每格的实际毫米数（例如 15 或 25）后再开始":
        "\"Square size\" must be a number: enter the actual square size in millimetres (e.g. 15 or 25) before starting",
    # 控制台 / 账本常见任务标题
    "枚举相机设备": "Enumerate camera devices",
    "后台枚举相机（单目）": "Enumerate cameras in background (mono)",
    "切换会话（双目）": "Switch session (stereo)",
    "加载单目内参文件": "Load mono intrinsics file",
    "加载单目内参文件（双目窗）": "Load mono intrinsics file (stereo window)",
    "打开会话选择器（双目）": "Open session picker (stereo)",
    "打开帧文件夹（单目）": "Open frames folder (mono)",
    "打开导出文件夹": "Open export folder",
    "打开原始逐张采集窗（Device90）": "Open Device90 manual capture window",
    "扫描会话列表": "Scan session list",
    "相机管理": "Camera Manager",
    "相机管理（单目）": "Camera management (mono)",
    "相机管理（双目）": "Camera management (stereo)",
    "重新读取标定/装置档案": "Reload calibration / rig profile",
    "Electron 工作台": "Electron workbench",
    "确认采集索引": "Confirm capture index",
    "链式输入自检": "Chain input self-check",
    "相机实际模式探测": "Probe camera live modes",
    "切换 Python 解释器": "Switch Python interpreter",
    "预览 {target}": "Preview {target}",
    "设置 {role} 相机角色": "Set {role} camera role",
    "校验数据 {session}": "Verify data {session}",
    "导出 zip：{name}": "Export zip: {name}",
    "离线单目：{session}（{method}）": "Offline mono: {session} ({method})",
    "中轴采集：新建序列": "Device90 capture: new sequence",
    "中轴采集：拍摄": "Device90 capture: shoot frame",
    "中轴采集：开始 B 段": "Device90 capture: start stage B",
    "中轴采集：确认后移": "Device90 capture: confirm step move",
    "3D 查看器": "3D viewer",
    "3D 查看器（数据管理打开）": "3D viewer (opened from Data Manager)",
    "3D 查看器 {session}": "3D viewer {session}",
    "双目实时三维检测": "Stereo live 3D detection",
    "双目录制": "Stereo recording",
    "双目标定": "Stereo calibration",
    "双目装置检查": "Stereo rig check",
    "拍单目标定图": "Capture mono calibration frames",
    "数据管理": "Data manager",
    "离线三维重建": "Offline 3D reconstruction",
    # help_content.py 补全（section titles + body paragraphs）
    "1920×1080 采图 vs 工业相机高速档的一致性": "1920x1080 Capture vs Industrial High-Speed Consistency",
    "3D 查看器：CSV 导出与快捷键": "3D Viewer: CSV Export and Shortcuts",
    "62 项 Daemon 媒体与偏好契约": "62-Method Daemon Media and Preferences Contract",
    "Electron 桌面工作台": "Electron Desktop Workbench",
    "Electron 桌面端入口": "Electron Desktop Entry",
    "FOV 视场角与标定同步": "FOV Alignment and Calibration Sync",
    "一致性字段与结果核对": "Consistency Fields and Result Verification",
    "两路共视 joint（平行双目）": "Joint Calibration (Parallel Stereo)",
    "中断、日志与排障": "Abort, Logs, and Troubleshooting",
    "中轴 90° device90：独立逐张采集": "Mid-Axis 90° (device90): Standalone Step Capture",
    "任务台审计追踪与账本 CSV 导出": "Task Ledger Audit Trail and CSV Export",
    "任务管理器与日志": "Task Manager and Logs",
    "分化线 relax_after 与覆盖范围": "Relax Threshold (relax_after) and Coverage",
    "单板链式 chain / 双板链式 chain_dual": "Single-Board (chain) / Dual-Board (chain_dual)",
    "单目内参采图与标定的完整步骤": "Mono Intrinsics Capture and Calibration Steps",
    "单目常见问题": "Mono Troubleshooting",
    "单目采图与高速档": "Mono Capture and High-Speed Mode",
    "双目三种标定方式": "Three Stereo Calibration Methods",
    "双目与中轴 90° 逐张采集向导": "Stereo and Device90 Step-by-Step Wizard",
    "启动方式与 Low-IL 兼容性": "Launch Modes and Low-IL Compatibility",
    "四种方式的唯一判据": "Criteria for Choosing Calibration Method",
    "安装包与桌面端": "Installer and Desktop App",
    "实时控制台全量追踪两类任务": "Live Console Tracking for Both Task Types",
    "容器怎么选：auto / mp4 / mkv / avi": "Choosing a Container: auto / mp4 / mkv / avi",
    "广角8参数畸变与固定主点": "8-Parameter Rational Distortion and Fixed Principal Point",
    "录制格式与容器": "Recording Format and Container",
    "总览四步导航、快捷键与外壳偏好持久化": "Overview 4-Step Nav, Shortcuts, and Shell Prefs",
    "数据管理：改名、导出、回收站与恢复": "Data Manager: Rename, Export, Trash, and Restore",
    "标定参数与质量门禁": "Calibration Parameters and Quality Gates",
    "标定失败与强制采用": "Calibration Failure and Forced Adoption",
    "标定板参数口径：内角点不是方格数": "Board Parameters: Inner Corners vs Squares",
    "标定质量诊断卡：0.6 m 深度不确定度": "Calibration Diagnostics Card: 0.6 m Depth Uncertainty",
    "格式协商：设备支持优先、用户选择其次": "Format Negotiation: Device Support First",
    "自包含安装包 SphereMotion-0.3.5-setup.exe": "Self-Contained Installer SphereMotion-0.3.5-setup.exe",
    "质量未达标：旁路保存与正式采用": "Below Quality Threshold: Side-Save vs Formal Adoption",
    "跨界面共享偏好记忆": "Shared Preferences Across Interfaces",
    "采集门限：停稳上限 / 清晰度下限 / 放宽模式": "Capture Gates: Stability / Sharpness / Relaxed Mode",
    "高速预设 720x300 @ 500+ FPS": "High-Speed Preset 720x300 @ 500+ FPS",
    "  **auto**（默认）：让设备格式决定，未压缩设备落 `.mkv` + HuffYUV 无损。\n  **mkv**：无损首选，长录制也用它 —— AVI 有经典单文件 2 GiB 上限，MKV 没有。\n  **avi**：与 mkv 同类可用，但长录制有 2 GiB 风险，程序会明确提示改 mkv。\n  **mp4**：体积最小、随处可播，但只能落 `mp4v`（有损）；本机 avc1 / H264 缺 OpenH264 DLL。要兼容性选 mp4。\n\n**`.mp3` 是纯音频，不是视频容器**，`--container mp3` 会被 argparse 直接拒绝；要视频请用 `mp4`。\n\n容器 / 编码器只是外壳，`--fps` 是给相机的请求值；容器标称帧率取相机协商值，真实节奏看 `left_times.csv` / `right_times.csv`。":
        "  **auto** (default): follows the device native format; uncompressed devices write lossless `.mkv` + HuffYUV.\n  **mkv**: preferred lossless format, also safe for long recordings (no 2 GiB AVI cap).\n  **avi**: usable like mkv, but long recordings hit the 2 GiB limit (the app warns to switch to mkv).\n  **mp4**: smallest size and universal playback, using lossy `mp4v` (OpenH264 DLL is absent for avc1/H264).\n\n**`.mp3` is audio-only, not a video container**; `--container mp3` is rejected by argparse—use `mp4` for video.\n\nContainer/codec is only the wrapper and `--fps` is requested; actual frame pacing is recorded in `left_times.csv` / `right_times.csv`.",
    "  **中断选中 / 中断全部**：先试优雅退出，3 秒不退再强制结束整棵进程树。不要直接关窗口 —— 那不会杀子进程，相机可能仍被占着。\n  **打开日志文件**：子进程任务日志在 `logs/tasks/<日期>/task*_<标题>.log`；GUI 回调异常写 `outputs/logs/gui_errors.log`，启动链写 `outputs/logs/launch.log`。\n  **瞬时操作**（角色绑定 / 枚举 / 保存）跑得太快，没有取消点，中断请求可能接不住 —— 状态条会说明。\n\n卡住时先看「正在运行」表里有没有你的任务、PID 是多少，再去日志里搜同一时间点。":
        "  **Stop selected / Stop all**: attempts graceful termination first, then force-kills the process tree after 3 s. Do not simply close the window—that leaves child processes holding the camera.\n  **Open log file**: subprocess logs are in `logs/tasks/<date>/task*_<title>.log`; GUI callback tracebacks go to `outputs/logs/gui_errors.log`, and launcher logs to `outputs/logs/launch.log`.\n  **Instant actions** (role binding / enumeration / saving) finish too fast to have a cancel point, as noted in the status bar.\n\nIf stuck, check the Running table for the task and PID, then search the logs around that timestamp.",
    "  **实测光轴夹角** `angle_deg`：从 R 算，是装置真实角度的唯一证据。\n  **基线 mm**：`||T||×1000`，和卷尺量到的比；差 >5% 先怀疑中轴 / 旋转方向或内参。\n  **err_left / err_right / RMS / epipolar RMS**：重投影与极线误差。好看不等于几何正确；parallel 的极线 RMS 是校正后 y 差，angled 的是 F 矩阵点线距，两种数字**不可比**。\n  **`intrinsics_suspect`**：左右 fx 差 >30% 或畸变异常，先复核内参。\n  **`consistency.rot_max_deg` / `trans_max_mm`**：多姿态解的一致性，强制采用前必看。\n  **`same_board_ref.warn`**：参考图之间板动了 / 对焦变了，外参不可信，重拍参考段。":
        "  **Measured angle** `angle_deg`: computed from R; the sole evidence of true rig angle.\n  **Baseline mm**: `||T||*1000`, compared against tape measurement; >5% difference indicates axis/sign or intrinsics issues.\n  **err_left / err_right / RMS / epipolar RMS**: reprojection and epipolar error (rectified y-diff in parallel vs F-matrix point-line distance in angled—not directly comparable).\n  **`intrinsics_suspect`**: left/right fx differs by >30% or abnormal distortion; recheck intrinsics.\n  **`consistency.rot_max_deg` / `trans_max_mm`**: multi-pose consistency; inspect before forced adoption.\n  **`same_board_ref.warn`**: board moved or focus shifted between reference shots; recapture reference frames.",
    "  **平行窗（joint）** 的「目标对数 张」就是收够多少对就停，没有「五个角都要拍到」这条约束 —— 面板上写得很清楚。\n  **大角度窗（chain / chain_dual）** 的「分化线 张」才是 `--relax-after`：在此之前覆盖要求 5/5（四角+中央全绿），拍够分化线张数后放宽到 4/5。这是为「零共视时凑齐五个角确实很难」准备的，不自动放宽，必须你填了张数并真的拍够。\n\n分化线不是质量上限，够 4/5 仍要继续收够目标张数；只想验证通路时用 `--target 8`，正式标定默认 40 对、最少 20 对才肯标。":
        "  **Parallel window (joint)**: Target pairs stops as soon as enough pairs are collected, with no 5-zone coverage requirement.\n  **Wide-angle window (chain / chain_dual)**: Relax threshold sets `--relax-after`: before reaching this count, 5/5 coverage (four corners + centre) is required; afterward it relaxes to 4/5. It never relaxes automatically unless you specify and reach this count.\n\nIt is not a quality cap—keep collecting up to the target count. Use `--target 8` for quick checks; formal calibration defaults to 40 pairs (minimum 20).",
    "  **广角8参数畸变**（`--rational-model`）：畸变从 5 参数换成 8 参数有理模型（径向 k1..k6 + 切向 p1/p2）。只在视场很广、画面边缘直线明显弯成弧时开；开了要多收姿态且必须铺到画面边角，姿态不够会过拟合 —— 重投影变小，外参与深度反而更差。默认关，和历史结果同口径。\n  **固定主点（少姿态防漂）**（`--fix-principal-point`）：把 (cx,cy) 固定在图像中心不参与优化。只在姿态少于约 10 个、或板始终在画面中央时开 —— 那种情况下主点会和焦距 / 畸变互相抵消而漂掉。代价是主点若真有装配偏差，会被强制带进所有结果且不报警。默认关。\n\n另一个常驻开关「把 FOV 应用到当前装置的左右相机」是装置级事实（档案的 `fov_apply`），标定和录制都服从它；大角度装置即使开也不裁剪。":
        "  **8-parameter rational distortion** (`--rational-model`): switches from 5 to 8 parameters (k1..k6, p1, p2). Enable only for wide-angle lenses with strong edge curvature, and cover all corners with plenty of poses to avoid overfitting. Off by default.\n  **Fix principal point** (`--fix-principal-point`): pins (cx, cy) to the image centre. Use only when <10 poses are available or the board stays centred; off by default so true optical offsets are not baked into results.\n\nThe persistent 'Apply FOV to active rig cameras' switch (`fov_apply`) governs both calibration and recording (ignored in wide-angle rigs).",
    "  · 检不到球：先看启动那行 `[颜色] … 生效阈值 H… S… V…`。不选颜色预设就是白 / 浅色球默认档（V>175、S<80），红球 / 橙球饱和度远高于 80，必然 0 检出。\n  · 镜面金属球：实时不支持（要 specular 种子，实时没有）；先录一段 → 点选球心 → 第④步离线。\n  · 深度不对：球径填错多少深度就错多少，单位是米，用卡尺量。\n  · 画面太暗：V 低于 70 检不到；固定曝光 / 白平衡 / 焦距再拍。":
        "  - Ball not detected: check the startup line `[Color] ... active thresholds H... S... V...`. Without a preset, the default is white/light ball (V>175, S<80), which gives 0 detections on red/orange balls.\n  - Mirror metal ball: not supported in live mode (needs specular seed); record first, pick centre, then run step 4 offline.\n  - Wrong depth: depth scales directly with ball diameter (in metres; measure with calipers).\n  - Too dark: V<70 cannot be detected; lock exposure/white-balance/focus.",
    "**仓库入口**：根目录跑 `run.bat electron` 直接启动，不用手敲 npm；提权被取消或只想看界面时用 `run.bat electron-skip-uac`。门厅工具条也有「Electron 工作台」按钮，只有仓库带 `electron/` 时才出现。\n  **Low-IL 兼容**：顶栏标出当前完整性级别 —— 普通权限 / 管理员 / 低完整性。程序文件带低完整性标签时明确告警，管理员重启仍受限时在弹 UAC 前先提示，不静默失败。\n  安装包 / 纯净包不带 electron，正式业务仍以 Tk 界面为准。":
        "**Repo entry**: run `run.bat electron` from the root (or `run.bat electron-skip-uac` without elevation); the Hub toolbar also shows the Electron Workbench button when `electron/` is present.\n  **Low-IL compatibility**: the top bar shows the current integrity level (Medium / High / Low) and warns before UAC if executables carry a Low integrity label.\n  Release installers/clean bundles omit Electron; formal workflows rely on the Tk GUI.",
    "**列数 / 行数**是**内角点**数量，不是方格数。8×5 的棋盘指每行 8 个内角点、共 5 行，对应 9×6 个方格 —— 数方格会多一个。\n**方格边长**按尺子量出来的实际印刷尺寸填（常见 25 mm），打印选「实际大小 / 100%」。它是本项目唯一与相机无关的长度真值：角点物点按 `square_mm/1000` 生成米制坐标，基线 `||T||×1000` 和全部三维尺寸都跟着它缩放 —— 填错多少，基线和深度就按比例错多少，而 RMS 照样好看。\n**目标距离**是相机到板的大致距离，用于估算视野覆盖，不是精确值。":
        "**Cols / Rows** count inner corners, not squares (an 8x5 board has 9x6 squares).\n**Square size** must be the ruler-measured printed size in mm (commonly 25 mm, printed at Actual Size / 100%). It is the sole camera-independent length truth: baseline and all 3D coordinates scale linearly with it.\n**Target distance** is an approximate distance for FOV coverage estimation.",
    "**双目工作台**：标定方式下拉给四种 —— 联合 joint（平行）、单板链式 chain、双板链式 chain_dual（零共视）、中轴 90° device90；切换方式时表单字段跟着变，参数在发请求前先校验，不合格直接拦下。\n  **中轴 90° 逐张采集**：固定步距 schema 2 向导，按「采集 → 重拍 / 推进 → 结束分段 → 切 B 面」逐站走，每站帧和 step_mm 都存在 session.json；不发 Z_A/Z_B，中途可 retake 重拍。\n  标定质量不达标时默认旁路保存，勾「强制采用」才覆盖正式标定，动作前有安全确认。":
        "**Stereo workbench**: supports joint, chain, chain_dual, and device90 calibration modes; form fields adapt dynamically and validate before launch.\n  **Mid-axis 90° step capture**: schema 2 fixed-step wizard guiding through Capture -> Retake/Advance -> End stage -> Switch to Side B, saving frames and step_mm to session.json.\n  Low-quality calibrations save aside by default unless Forced Adoption is explicitly confirmed.",
    "**启动**：根目录跑 `run.bat electron`，或点门厅工具条的「Electron 工作台」按钮（只有仓库带 `electron/` 时才出现），不用手敲 npm；不想提权就用 `run.bat electron-skip-uac`。\n  Electron 已接通 **59 个 daemon RPC 与 9 个视图**，逐功能操作说明见「Electron 桌面工作台」分区。\n  它仍是实验原型（package.json 写明 not a replacement of the Python GUI），不进安装包 / 纯净包，正式业务结论以 Tk 界面为准。":
        "**Launch**: run `run.bat electron` (or `run.bat electron-skip-uac`), or click Electron Workbench in the Hub when `electron/` exists.\n  Electron connects **59 daemon RPCs and 9 views**.\n  It remains an experimental prototype and is excluded from release installers; formal workflows use the Tk GUI.",
    "**四步快速导航条**：总览页顶部是 `.qs-strip` 四张卡片 —— ① 相机绑定、② 标定质量、③ 录制与数据、④ 三维与帮助，卡片直接显示就绪 / 待办状态，点一下跳到对应视图。\n  **快捷键**：`Ctrl+1..9` 按侧栏顺序跳到第 N 个视图，`Ctrl+/` 打开操作指南并聚焦搜索框；正在输入框打字时不抢键。\n  **外壳偏好持久化**：主题、样式预设、侧栏折叠与启用模块经 shell:readPrefs / shell:writePrefs 存在 outputs/electron_userdata/shell_prefs.json，不写工作区 config/；只认四个白名单键，临时文件加改名原子落盘，白名单外的键直接拒绝。":
        "**Four-step quick strip**: Overview top cards (1. Cameras, 2. Calibration, 3. Record & Data, 4. 3D & Help) show readiness and jump directly to each view.\n  **Shortcuts**: `Ctrl+1..9` switches views; `Ctrl+/` opens Help and focuses search (ignored while typing in inputs).\n  **Shell preferences**: theme, preset, sidebarCollapsed, and enabledModules persist atomically via shell:readPrefs/writePrefs to `outputs/electron_userdata/shell_prefs.json` without touching workspace `config/`.",
    "**棋盘内角点 列×行** = 每行 / 每列的内角点个数，不是黑白方格数。8×5 指每行 8 个内角点、共 5 行，对应 9×6 个方格；数方格会多算一个，角点检测永远失败。\n\n**方格 mm** 按尺子量出来的实际印刷尺寸填（常见 25 mm），打印时选「实际大小 / 100%」。`BoardSpec.object_points()` 把角点坐标乘 `square_mm/1000` 生成米制物点；基线 `||T||×1000` 和所有三维坐标都按这个尺度解出来 —— 填错多少，基线和深度就按比例错多少，而重投影 RMS 照样可以很好看。\n\n打印用 `make_calibration_board.py --cols 8 --rows 5 --square 25 --page a4-landscape`，同一组合同时出 png 和 pdf。":
        "**Board inner corners (Cols x Rows)** count internal intersections, not squares (8x5 = 9x6 squares; counting squares makes corner detection fail).\n\n**Square mm**: enter the ruler-measured printed square size (commonly 25 mm, printed at Actual Size / 100%). `BoardSpec.object_points()` scales everything by `square_mm/1000`.\n\nGenerate printable boards with `make_calibration_board.py --cols 8 --rows 5 --square 25 --page a4-landscape` (outputs PNG and PDF).",
    "**预设视角**：3D 透视 / 俯视 XY / 正视 XZ / 侧视 YZ 一键切换，另有重置视角；画布 60fps，可缩放、平移。\n  **快捷键**：Space 在视图激活时切换播放 / 暂停（焦点在输入框上时不触发）；倍速滑块控制回放快慢。\n  **CSV 导出**：点「导出 CSV」把逐帧轨迹点落盘，没有轨迹点时给出可行动提示，不会导出空文件。\n  数据由 viewer.trajectory 读取，daemon 不可用时回落旧 trajectory 桥。":
        "**Preset views**: one-click 3D perspective, Top XY, Front XZ, Side YZ, and Reset; 60fps zoom/pan canvas.\n  **Shortcuts**: Space toggles Play/Pause when active (ignored in text inputs); speed slider adjusts playback.\n  **CSV export**: writes per-frame 3D points via 'Export CSV' with actionable feedback if empty.\n  Reads via `viewer.trajectory`, falling back to the legacy bridge when needed.",
    "Electron 与 Tk 共用同一份偏好文件 config/gui_state.json：在任一界面改的棋盘行列数、方格边长、门限、容器默认值，另一界面打开就认账。\n  底层对应 prefs.get / prefs.set，只接受 mono. / stereo. / board. 三个前缀的输入；派生量和路径类键一律不收，防止它变成任意配置写入口。\n  注意它只存 UI 输入，标定结果、相机绑定仍走各自的正式路径。":
        "Electron and Tk share `config/gui_state.json`: changes to board dimensions, gates, or container defaults carry across both UIs.\n  Backed by `prefs.get` / `prefs.set`, accepting only `mono.`, `stereo.`, and `board.` prefixes (derived values and file paths are rejected).\n  Stores UI inputs only; calibrations and camera bindings use their own formal files.",
    "FOV（视场角）管理在装置档案页，记录两路镜头的视场差：尺度 left→right、裁剪框 (x,y,w,h)、共同输出尺寸与裁剪余量。\n  **标定同步**：勾选「应用到当前装置」后，标定与录制都服从同一份裁剪参数；数据源唯一是装置档案，FOV 管理器、双目窗、录制链路看到的字段始终一致。\n  大角度（angled）装置不做 FOV 裁剪：两路近乎不共视，单应裁剪没有物理意义，程序会明确忽略。\n  底层对应 fov.get / fov.set / fov.reset 三个 RPC。":
        "FOV management lives in Rig Profiles and records left->right scale, crop box `(x,y,w,h)`, common output size, and margin.\n  **Sync**: enabling 'Apply to active rig' keeps calibration and recording aligned to the same profile crop.\n  Wide-angle (`angled`) rigs ignore FOV cropping because the views barely overlap.\n  Backed by `fov.get`, `fov.set`, and `fov.reset` RPCs.",
    "`--container` 默认 `auto`。协商顺序：\n  1. 看设备原生格式（H264 / MJPG / mp4v / raw），定编码器候选和容器候选优先级（raw 先试无损 HFYU / FFV1）；\n  2. 用户显式选的容器**先试**设备兼容编码器；\n  3. 本机 writer 打不开就回落到设备支持的容器。\n\n不靠 `isOpened()` 判可用 —— 实测 mp4 + HFYU / FFV1 会被 FFmpeg 静默换成 h264 且假成功，探针写两帧读回校验 FourCC 才认。协商的五个字段（设备格式 / 用户选择 / 实际容器 / 编码器 / 判定理由）写进日志和 `session.json.environment`。":
        "`--container` defaults to `auto`. Negotiation order:\n  1. Inspect native device format (H264 / MJPG / mp4v / raw) to rank codecs and containers (raw tries lossless HFYU / FFV1 first);\n  2. Explicit user container tries device-compatible codecs first;\n  3. Fall back to a supported container if the local writer fails.\n\nAvailability is verified by writing two probe frames and reading back FourCC (not `isOpened()` alone), recording all 5 negotiation fields in `session.json.environment`.",
    "`--high-speed` = 曝光 **100 µs** + **720×300** 居中 ROI + 请求 **526 fps**。本机 GenTL 工业相机双路实测各约 522 fps；720×540 时Type-A 链路只有约 325 fps，所以高速必须裁 ROI。\n\n**ROI 会改变 `image_size`，旧标定立刻作废**：720×540 的标定不能拿来录 720×300，程序会在录制 / 实时入口核对并拒绝。拍标定图、标定、录制、实时四处必须同一档：`capture_board.py --high-speed` 会一起把曝光压到 100 µs，避免「录的是高速档、拍板图还用 5000 µs」。只想换曝光不改 ROI 时用 `--exposure-us 100` 并显式给 `--width/--height`。\n\n高速开关目前只在命令行（`record_stereo.py` / `run_realtime_stereo.py` / `calibrate_stereo.py`），GUI 默认仍是 24 fps 档；装置档案`工业相机大角度高速720x300` 已按 720×300@526 配好。":
        "`--high-speed` sets **100 us** exposure + **720x300** centred ROI + **526 fps** request (~522 fps measured dual-GenTL vs ~325 fps at 720x540).\n\n**ROI changes `image_size` and invalidates prior calibrations**: capture, calibration, recording, and live detection must all use the same profile (`capture_board.py --high-speed` also sets 100 us). Use `--exposure-us 100` with explicit `--width/--height` to change exposure without ROI.\n\nCurrently CLI-only (`record_stereo.py` / `run_realtime_stereo.py` / `calibrate_stereo.py`); GUI defaults to 24 fps.",
    "daemon_v1 契约唯一来源是 apps/bridge/daemon_v1.py 的 RPC_METHODS，当前登记 **62 个**方法、分 12 组；S7 媒体组新增 media.preview.status（预览槽与仲裁历史）、media.preview.stop_all（一次性释放预览）、media.snapshot（单帧 base64 JPEG，取不到就回结构化不可用错误），配套只读端点 `GET /media/status`。\n  采图 / 录制 / 体检前 daemon 自动调用预览仲裁释放占用机位；偏好仍走 prefs.get / prefs.set，与 Tk 共用 config/gui_state.json，只收白名单前缀。契约可经 `GET /schema` 自描述发现。":
        "The single source of truth for daemon_v1 is `RPC_METHODS` in `apps/bridge/daemon_v1.py` (**62 methods** across 12 groups), including S7 media controls (`media.preview.status`, `media.preview.stop_all`, `media.snapshot`, and `GET /media/status`).\n  Before capture/recording/doctor, the daemon arbitrates and releases busy preview slots; prefs share `config/gui_state.json` via `prefs.get`/`prefs.set`, discoverable at `GET /schema`.",
    "「高级」折叠区里两个手填门限：\n  **停稳上限 px** —— 连续两帧角点位姿变化的上限（默认 3 px）。手持时每个姿势停稳约 1 秒，程序自动挑停稳的那几帧；板在动就收不进去。\n  **清晰度下限** —— 传入 `--min-sharpness`。真正生效的是相对门限：低于本组中位数 40% 的帧被拒；focus = Laplacian 方差 × 每格像素数，与格子大小无关，整组都软只提示不拒收。\n\n**放宽模式（手持拍摄）** 只放松面积 / 边距 / 亮度三项，不会覆盖你手填的停稳上限和清晰度下限 —— 面板上那行提示是字面意思。":
        "Two manual gates in the Advanced collapsible section:\n  **Max motion (px)**: max corner displacement between consecutive frames (default 3 px) to pick steady poses.\n  **Min sharpness**: passed as `--min-sharpness`; frames below 40% of the batch median focus are rejected (with size-normalized Laplacian variance).\n\n**Relaxed mode (handheld)** only relaxes area, margin, and brightness gates—it never overrides your stability or sharpness limits.",
    "两路 90°、板一次只能正对一台时用。它有自己独立的采集窗「中轴90°独立逐张采集」：手动逐张、状态机推进，**预览会自适应缩放**以便看清整块板；主步骤表单做了简化，**不显示分化线和「④同框相机」**（这两项是链式窗的东西，90° 装置用不上）。\n\n流程：先把装置复位到机械起点 k=0、板绕中心中轴转 90°，分别拍 A / B 两段正对停稳图；它**必须先有一份双目内参**（.npz 里的 K/D，不要 `mono_calibration.json`），外参由程序自己重新解。卷尺量两镜头中心距强烈建议填 —— 装反或中轴方向错时，它是少数能自动报警的证据（偏差 >5% 判不可用）。\n\n没有内参文件时用「采集双路内参图」按钮补一组，落在 `outputs/d90_intrinsics/`，再回填到「内参文件 / 目录」。":
        "Use when cameras are ~90 deg apart and the board faces one camera at a time. Its dedicated 'Mid-Axis 90° Step Capture' window scales previews automatically and hides chain-only fields.\n\nWorkflow: reset to k=0, rotate 90 deg around the mid-axis, and capture steady A/B stages. Requires stereo intrinsics (K/D in `.npz`, not `mono_calibration.json`); entering tape-measured lens spacing catches reversed or misoriented axes (>5% discrepancy).\n\nIf missing intrinsics, use 'Capture Dual Intrinsics Frames' (`outputs/d90_intrinsics/`).",
    "两路看不到同一区域时用，判据只有一条：录制时两路画面里有没有重叠。\n  **单板链式 chain**：只剩一处能同时看到整块板。要拍 left / right 内参图 + 一组板不动的 ref_left / ref_right。\n  **双板链式 chain_dual**：两路完全看不到同一区域。两块板固定在同一支架，另需一对参考图和一张同时拍到 A/B 两板的图。没有可用内参时先在**同一分辨率**下跑一次 chain_dual，它会把 K1/D1/K2/D2 和 R/T 一起写进新的 `.npz`。\n\n四段图落在 `outputs/chain_frames/<时间戳>/`，GUI 提供「采集标定板图…」「重拍某一步…」「检查链式输入」三个入口。参考段要求板完全不动，动了这一组就废。":
        "Use when the two cameras have little or no overlapping FOV during recording.\n  **chain (single board)**: capture left/right intrinsics plus stationary ref_left/ref_right.\n  **chain_dual (dual boards)**: two boards fixed on one rig, plus reference shots and a joint A/B shot; writes K1/D1/K2/D2 and R/T into a new `.npz`.\n\nFrames save under `outputs/chain_frames/<timestamp>/` via 'Capture board frames…', 'Retake step…', and 'Check chain inputs'. Keep the board completely still during reference shots.",
    "两路能同时看到同一块板时用。一次拍完、两路外参直接解出来，最省事也最准；深度靠校正后的视差，0.6 m 处半径项误差约 ±0.35 mm。\n\n采集档必须能双开（本机 1920×1080@30）。标定启动时还会自动估一次 FOV 对齐：较窄一路做参考、较广一路裁到共同视场，两路统一到不放大任何一路的共同尺寸；估不出来直接退出 1，不会按原生分辨率硬标。\n\njoint 不存标定图（只在内存里取帧），所以「找不到上次的照片」通常是没存，不是丢了。":
        "Use when both cameras see the same board together. Captures in one pass with direct extrinsics and stereo rectification (~+/-0.35 mm at 0.6 m).\n\nBoth cameras must open in the same profile (1920x1080@30 locally); FOV alignment auto-crops the wider view to the shared region without upscaling (exits 1 if alignment cannot be estimated).\n\njoint keeps frames in memory only without saving board images to disk.",
    "任一窗口都能开任务管理器（`ConsoleWindow`），它是唯一能中断任务的窗口。\n  **正在运行**（上方）与**全部任务**（下方）两张表，列是 # / 任务 / PID / 已运行 / 状态；状态含「运行中 / 完成 / 返回码 N」，质量差会并到「完成」那行，没停干净会标「未停干净」。\n  **独立子进程任务**由 TaskRunner 管，带 PID 和日志；\n  **进程内动作任务**（相机枚举 / 预览 / 角色绑定 / 导出…）不经过TaskRunner，控制台用轮询任务账本（mtime / size）的办法让它们也出现在表里 —— 以前它们执行完就消失，用户以为「管理器里没记录」。":
        "Task Manager (`ConsoleWindow`) can be opened from any window and is the only place to abort running tasks.\n  Shows both **Running** (top) and **All Tasks** (bottom) tables with #, Task, PID, Elapsed, and Status.\n  **Subprocess tasks** are managed by TaskRunner with PID and logs; **in-process actions** (enumeration, preview, role binding, export) appear via ledger polling (`mtime`/`size`) so they are also tracked.",
    "单目走另一条链：先采标定板图，再标内参，深度靠已知球径先验 `Z = f·D/(2r)`。\n  1. 单目窗「① 采图」用 `capture_board` 采一组多姿态图，落在 `outputs/mono_calib_frames/<时间戳>/`（`_current.json` 是采过一次才写，别当固定结构）；\n  2. 「② 标定」跑 `calibrate_mono.py`，得到 `config/mono_calibration.json`（一台相机的 K/D，不是双目 .npz）；\n  3. 颜色阈值另跑 `calibrate_color.py --camera 0`，拖到掩膜里只有球是白的再按 `s`；焦距用 `calibrate_focal.py --camera 0 --distance 1.0 --ball-diameter 0.04` 把球放在量好的距离上，绿圈稳定后按 `s`；\n  4. 运行时把配置带上，球径单位是**米**（`--ball-diameter 0.04`）。\n\n分辨率 / 镜头设置变了就必须重标；单目误差比双目大一个量级，它解决的是「只有一台相机也能测」，不是替代双目。":
        "Mono uses a single-camera chain: capture board frames -> calibrate intrinsics, estimating depth from known ball diameter (`Z = f*D/(2r)`).\n  1. Step 1 Capture saves multi-pose frames to `outputs/mono_calib_frames/<timestamp>/`.\n  2. Step 2 Calibrate runs `calibrate_mono.py` to write `config/mono_calibration.json`.\n  3. Tune colour with `calibrate_color.py` or single-point focal length with `calibrate_focal.py --ball-diameter 0.04 --distance 1.0`.\n  4. Ball diameter passed to runtime is in **metres**; re-calibrate whenever resolution or lens focus changes.",
    "单目页 `#mono-diag-card`、双目页 `#stereo-diag-card` 是只读的标定质量诊断卡，实时展示质量事实，不在卡片里改任何标定。\n  单目卡给出焦距 / 直径 / 系统半径偏差分量；双目卡列出**0.6 m 深度 σ（mm）**等不确定度指标，复检会触发 stereo.verify_calib 并刷新卡片。\n  你勾「强制采用」收下未过门槛的标定时，卡片显示「用户强制采用（已保留原始告警）」，原始判定和告警清单原样保留可溯源；强制保存的不可用标定另有「标记不可用」徽标，不会把差结果伪装成合格。":
        "Read-only diagnostic cards (`#mono-diag-card`, `#stereo-diag-card`) display live calibration quality metrics without mutating calibration.\n  Mono shows focal/diameter/radius components; stereo shows 0.6 m depth uncertainty sigma (mm) and refreshes on `stereo.verify_calib`.\n  Forced adoption preserves all original warnings and displays an 'User adopted (original warnings retained)' / unusable badge.",
    "原则只有一条：**拍标定图、标定、录制、实时必须同一采集档**，否则深度按比例错且看不出来。\n\n  **UVC / MSMF 双路**：本机唯一稳定双开的是 1920×1080@30。装置档案填这一档；`capture_board` 默认的 2560×1440 会让其中一路会话失效 —— 标定记成 2560、录制只能 1080，永远对不上。\n  **GenTL 工业相机**：不吃 1920×1080 安全档。按 serial 身份寻址，档位由 `gentl_modes` 决定（高速预设 > 显式宽高 > 标定档 > 档案档 > 相机最高）。此时界面不填宽高，让相机走原生最高档；强行填 1920×1080 会把原生最高档顶掉。\n\n`_gentl_report.py` 记录设备节点写入的 applied / rejected，「设了 720×300 却拿到全幅」不再静默。":
        "One rule: **board capture, calibration, recording, and live tracking must share the exact same capture profile**, or depth scales silently wrong.\n\n  **UVC / MSMF dual**: use the verified dual-open profile (1920x1080@30 locally) in the rig profile.\n  **GenTL industrial**: addressed by serial; leave UI width/height blank unless overridden (`gentl_modes` precedence), and check `_gentl_report.py` applied/rejected fields.",
    "左侧会话列表、右侧详情，点一行看帧数、标定与产物检查结果。\n  **改名 / 标签**：直接改会话名与分组标签；**导出**：按会话导出脱敏压缩包，默认不含视频。\n  **回收站**：「移入回收站」是软删除，数据进回收站不永久删；在「回收站」标签页可一键恢复，也可切换校准档案。\n  所有写操作走 daemon 的 data.* RPC，daemon 不可用时回落旧动作桥，不弹窗。":
        "Session list on the left, details on the right showing frame counts, calibration, and product checks.\n  **Rename / Tag**: edit session labels and group tags; **Export**: build sanitized archives (video excluded by default).\n  **Trash**: soft-delete moves data to `_trash` for one-click restore or calibration profile switching.\n  Writes go via daemon `data.*` RPCs with fallback to the legacy action bridge.",
    "帧率由相机决定：UVC 双路本机 1920×1080@30 稳定；GenTL 工业相机走高速档（`--high-speed` = 100 µs 曝光 + 720×300 ROI + 请求 526 fps，实测两路各约 522 fps）。时长看球的运动：至少要覆盖完整的一圈或一段轨迹，太短的话三维点太少、看不出形状。\n\n录制时不要动相机和支架 —— 标定是相对位置，动了就得重标。容器与编码器按「设备支持优先、用户选择其次」协商，详见「录制格式与容器」分区。":
        "Frame rate depends on the camera (1920x1080@30 on UVC; ~522 fps on GenTL with `--high-speed` 720x300 ROI @ 100 us). Record long enough to cover a full arc or trajectory.\n\nDo not move cameras or mounts after calibration. Container and codec follow device-first negotiation.",
    "按「两路还能不能同时看到同一块板」单选：\n  · 还能充分共视 → 回「平行双目」窗用 joint；\n  · 只剩一处能同时看到整块板 → chain；\n  · 完全看不到同一区域 → chain_dual；\n  · 两路 90°、板一次只能正对一台 → device90。\n\n选错不会崩，几何前提不成立时残差仍可能好看；不要拿 RMS 当判据。装置真实夹角由标定 R 算出来（`angle_deg`），不写死 90°。":
        "Choose by whether both cameras see the same board simultaneously:\n  - Substantial shared view -> `joint` in Parallel Stereo;\n  - Board visible to both at one shared pose -> `chain`;\n  - Zero shared FOV -> `chain_dual`;\n  - ~90 deg layout facing one camera at a time -> `device90`.\n\nTrue rig angle is solved from R (`angle_deg`), never hardcoded to 90 deg.",
    "进程内动作（kind=action，如相机枚举 / 预览 / 角色绑定 / 导出）不产生独立日志文件；task.log 检测到这类任务时，从共享账本合成任务键、来源、宿主 PID、状态 / 退出码、起止时间、耗时与 Meta，响应带 `synthetic: true`，日志面板不再显示空状态。\n  任务台点「导出任务账本 CSV」，按当前状态 tab + 关键词筛选一键导出 tasks_ledger.csv，列含 key / title / kind / source / status / exit_code / pid / started_at / duration_s；UTF-8 BOM + CRLF，Excel 直接打开不乱码，本地下载不另开通道。":
        "In-process actions (`kind=action`, e.g. camera scan, preview, role binding, export) have no separate log file; `task.log` synthesizes key, source, host PID, status/exit code, timestamps, duration, and meta from the shared ledger (`synthetic: true`).\n  Click 'Export Task Ledger CSV' to export filtered rows (`tasks_ledger.csv`, UTF-8 BOM + CRLF for Excel).",
    "默认拦：标定结果 `not ok` 时 `StereoRig.from_result()` 直接抛错，绝不静默生成参数。GUI 里「强制采用标定结果…」是**二次确认**的链路测试档：\n  1. 不加 `--force-save` 时，质量差的产物只另存为旁路文件，激活装置档案绝不改动；\n  2. 点「强制采用…」确认后，子进程带 `--force-save` 把结果写进**正式标定路径**，可直接用于录制与三维分析；\n  3. 写入前先把旧标定备份到同目录 `_before_force_<时间戳>`（.npz / .json 两份）；\n  4. 落盘 JSON 的 `quality` 里写死 `forced_unusable=True` / `usable=False`，原始质量告警保留供溯源。\n\n弹窗会把 `rot_max_deg` / `trans_max_mm` 和正式路径摆出来给你判断；取消则按默认旁路处理。":
        "Blocked by default: `StereoRig.from_result()` raises when `not ok` instead of silently emitting bad parameters. 'Adopt calibration result…' requires explicit confirmation:\n  1. Without `--force-save`, poor results save aside and leave the active rig profile untouched;\n  2. Confirmed runs pass `--force-save` to write the formal calibration path;\n  3. Existing `.npz`/`.json` are backed up as `_before_force_<timestamp>` first;\n  4. Saved JSON records `forced_unusable=True` / `usable=False` with original warnings preserved.",
    # ---- 2026-12-14 Wave 3 Tk 修复新增文案 ----
    "当前装置档案缺失：{name}": "Active rig profile not found: {name}",
    "量 FOV 已中断，档案未改": "FOV measurement cancelled; profile left unchanged",
    "录制时长「{secs}」无效：请填大于或等于 0 的数字（秒）":
        "Invalid recording duration \"{secs}\": enter a number >= 0 (seconds)",
    "color 一帧都没检出，已用 hough 重试一遍（你的偏好 auto 不变，下次打开仍按 auto）…":
        "Color detected 0 frames; retrying once with hough (your auto preference stays unchanged)…",
    "一帧都没检出（结果为空，已写降级标记）：检测器不适合这颗球。把「检测器」换成 hough 或 fusion 再跑一次，或先「点选球心」":
        "0 frames detected (empty trajectory, marked degraded): detector does not fit this ball. Switch Detector to hough or fusion and rerun, or Pick ball centre first",
    "离线检测未跑成功（退出码 2）：视频打不开、为空帧或参数有误":
        "Offline detection failed (exit code 2): cannot open video, empty frames, or invalid arguments",
    "[外部任务 PID {pid}] 已确认停掉": "[External task PID {pid}] confirmed stopped",
    "[外部任务 PID {pid}] 未能确认停掉，可能已结束或无权限":
        "[External task PID {pid}] could not confirm stop (may have exited or lack permission)",
    "「棋盘内角点」列数和行数必须是整数（至少为 2）":
        "\"Board inner corners\" cols and rows must be integers (>= 2)",
    "「棋盘内角点」列数和行数必须 ≥ 2": "\"Board inner corners\" cols and rows must be >= 2",
    "棋盘规格无效：{error}": "Invalid chessboard specification: {error}",
    "seed 帧不能为负数。": "Seed frame cannot be negative.",
    "读不到第 {frame} 帧（可能超出视频总帧数）；保留当前画面与点选。":
        "Cannot read frame {frame} (may exceed total frames); keeping current frame and clicks.",
    # ---- 2026-12-14 Wave 4 opencode 修复新增文案 ----
    "正在扫描可清理项…": "Scanning cleanable items…",
    # ---- 2026-12-15 Wave 7 worker3 后台化与失败提示 ----
    "正在扫描会话…": "Scanning sessions…",
    "正在导出轨迹数据…": "Exporting trajectory data…",
    "正在统计待清理文件…": "Measuring cleanup targets…",
    "还没跑过三维（没有 traj3d.csv）": "3D has not been run yet (no traj3d.csv)",
    # ---- 2026-12-15 Wave 8 worker3 参数链路修复新增文案 ----
    "曝光必须是数字": "Exposure must be a number",
    "曝光必须是有限的非负数（微秒）":
        "Exposure must be a finite non-negative number (microseconds)",
    "实时三维只支持 color / motion 两种检测器（{method} 在实时里跑不到帧率）；"
    "请改回纯色球 color 或选 motion 后重试（离线三维仍可用其它检测器）":
        "Realtime 3D only supports the color / motion detectors ({method} cannot "
        "keep up in real time); switch back to a solid-color ball (color) or "
        "choose motion and retry (offline 3D can still use other detectors)",
    "中轴 90° 逐张采集只支持中轴 x 或 y（负向请用旋转角 -90）；当前填的是「{axis}」":
        "Device90 per-shot capture only supports rotation axis x or y (use "
        "rotation angle -90 for the negative direction); current value: \"{axis}\"",
    "当前会话记录的旋转轴/角度是 {axis} / {angle:g}°，与界面填写的 "
    "{ui_axis} / {ui_angle:g}° 不一致；schema 2 会话以采集时记录为准，"
    "请改回一致或新建采集序列":
        "The session records rotation axis/angle {axis} / {angle:g}°, which "
        "differs from the UI {ui_axis} / {ui_angle:g}°; schema 2 sessions use "
        "the recorded geometry — match it or create a new capture sequence",
    # ---- 2026-12-15 Wave 9 任务管理器与阶段标签 ----
    "重试选中": "Retry selected",
    "清理已完成": "Clear finished",
    "仅看选中任务": "Only selected task",
    "清空日志": "Clear log",
    "校准": "Calibration",
    "重建": "Reconstruction",
    "硬件能力直读": "Hardware capabilities read",
    "成对自适应": "Adaptive pairing",
    # ---- 2026-12-16 Wave 17 Worker 2：门厅装置状态 / 控制台任务标题 / 强制采用弹窗 ----
    "默认装置档案创建失败：{exc}": "Failed to create default rig profile: {exc}",
    "装置档案读不了：{exc}": "Cannot read rig profile: {exc}",
    "双目标定读不了：{exc}": "Cannot read stereo calibration: {exc}",
    "单目标定读不了：{exc}": "Cannot read mono calibration: {exc}",
    "装置档案「{prof}」指定的标定文件不存在：{name}。"
    "门厅按「未标定」显示；录制/重建链路的 "
    "`resolve_calibration_base()` 会直接报错拦下，"
    "不再拿别套装置的几何顶替 —— 先给这套装置标定":
        "Rig profile \"{prof}\" points to a missing calibration file: {name}. "
        "The hub shows \"uncalibrated\"; recording/reconstruction paths call "
        "`resolve_calibration_base()` and stop with an error instead of "
        "borrowing another rig's geometry — calibrate this rig first",
    "标定未登记来源装置（老文件），不校验档案身份":
        "Calibration has no source rig recorded (legacy file); rig identity is not checked",
    "这份标定登记属于装置档案「{bound}」，但当前未设置装置档案":
        "This calibration is registered to rig profile \"{bound}\", but no rig profile is currently active",
    "这份标定属于装置档案「{bound}」，当前是「{cur}」—— 请确认用对了标定，或给当前装置重新标定":
        "This calibration belongs to rig profile \"{bound}\" while the active profile is \"{cur}\" — confirm the right calibration is used, or recalibrate for the active rig",
    "未知": "Unknown",
    "打开会话工作台": "Open session workbench",
    "复检双目标定": "Verify stereo calibration",
    "结束旧实例": "End old instance",
    "启动自检": "Startup checks",
    "点选单目种子球心": "Pick mono ball center seed",
    "点选球心（双目）": "Pick ball center (stereo)",
    "切换链式标定会话": "Switch chain calibration session",
    "打开链式会话文件夹": "Open chain session folder",
    "恢复链式标定回收批次": "Restore chain calibration junk batch",
    # ---- 2026-12-16 Wave 19 Worker 1：原生 MF 直连预览 + 一键重置驱动 ----
    "重置驱动": "Reset driver",
    "正在重置相机驱动，请稍候…": "Resetting camera driver, please wait…",
    "仅 USB 物理设备支持驱动重置":
        "Only physical USB devices support driver reset",
    "已软重启该相机 USB 驱动，正在重连…":
        "Camera USB driver restarted; reconnecting…",
    "需要管理员权限才能重置驱动：请用桌面启动器（launcher.exe）或"
    "「管理员重启」后再点，或直接拔插一次该相机 USB":
        "Administrator rights are required to reset the driver: use the "
        "desktop launcher (launcher.exe) or Restart as Admin and try again, "
        "or unplug and replug this camera's USB once",
    "找不到 pnputil：无法重置驱动，请直接拔插一次该相机 USB":
        "pnputil not found: cannot reset the driver; unplug and replug this "
        "camera's USB once",
    "重置驱动超时（15 秒）：请直接拔插一次该相机 USB":
        "Driver reset timed out (15 s); unplug and replug this camera's USB once",
    "重置驱动失败：{exc}": "Driver reset failed: {exc}",
    "重置驱动失败（返回码 {rc}）：{detail}":
        "Driver reset failed (exit code {rc}): {detail}",
    "重置驱动失败（返回码 {rc}）": "Driver reset failed (exit code {rc})",
    "MF 原生预览没有返回画面": "Native MF preview returned no frame",
    # ---- 2026-12-16 Wave 20 Worker B：数据管理「识别与清晰度摘要」 ----
    "识别与清晰度摘要": "Recognition & clarity summary",
    "在左侧选中一条会话，可查看识别帧数、精度与清晰度。":
        "Select a session on the left to see matched frames, precision, and clarity.",
    "识别帧数：{matched}/{total} ({pct:.1f}%)":
        "Matched frames: {matched}/{total} ({pct:.1f}%)",
    "识别帧数：尚未分析": "Matched frames: not analyzed yet",
    "定位精度：残差 {res:.2f} px · 极线 {epi:.2f} px":
        "Positioning precision: residual {res:.2f} px · epipolar {epi:.2f} px",
    "定位精度：残差 {res:.2f} px":
        "Positioning precision: residual {res:.2f} px",
    "定位精度：极线 {epi:.2f} px":
        "Positioning precision: epipolar {epi:.2f} px",
    "定位精度：—": "Positioning precision: —",
    "标注清晰度：{res}（HD 抗锯齿）":
        "Annotation clarity: {res} (HD anti-aliased)",
    "标注清晰度：已生成（旧版）": "Annotation clarity: generated (legacy)",
    "标注清晰度：暂无标注视频": "Annotation clarity: no annotated video",
    "轨迹可用：可打开 3D 查看器或导出":
        "Trajectory available: open the 3D viewer or export",
    # ---- 2026-12-16 中轴 90° 真实机械结构：底线原点偏移 + 垂直导轨 ----
    "底线偏移 mm": "Bottom-line shift mm",
    "底线原点偏移 (mm)": "Bottom-line origin shift (mm)",
    "A原点沿底线→B原点（右+/左-）":
        "A origin along bottom line → B origin (right + / left -)",
    "底线原点偏移必须是有限数字（可正/负/0）":
        "Origin shift along the bottom line must be a finite number "
        "(positive, negative, or 0)",
    "当前会话记录的底线原点偏移 origin_shift_mm={shift:g} mm，与界面填写的 "
    "{ui_shift:g} mm 不一致；schema 2 会话以采集时记录为准，"
    "请改回一致或新建采集序列":
        "The session records bottom-line origin shift origin_shift_mm={shift:g} mm, "
        "which does not match the UI value {ui_shift:g} mm; schema 2 sessions use "
        "the value recorded at capture time — make them match or create a new "
        "capture sequence",
    "A 原点 k=0": "A origin k=0",
    "沿底线偏移": "Offset along bottom line",
    "B 原点 k=0": "B origin k=0",
    "绕中轴旋转 90°": "Rotate 90° about the mid-axis",
    "A 后移 +Δd": "A moves back +Δd",
    "B 后移 +Δd": "B moves back +Δd",
    "A/B 各沿各自相机方向后移 +Δd":
        "A/B each move back +Δd along their own camera direction",
    "已从 A 段机械原点沿棋盘底线移动 {shift:g} mm 到达 B 段机械原点 k=0，"
    "并绕中轴旋转 90°？后续 B 段沿右相机方向逐站后移。":
        "Moved {shift:g} mm along the board bottom line from the A-stage mechanical "
        "origin to the B-stage mechanical origin k=0, and rotated 90° about the "
        "mid-axis? Subsequent B stations move back along the right camera direction.",
    "确认复位并旋转": "Confirm reset and rotation",
}

#: 纯标点的显示替换。它们没有中文，不能放进 `SEED`（种子词典的契约是
#: “key 含中文”）；但状态条拼接动态句时仍需要按当前语言取分隔符。
PUNCT = {"；": "; ", "，": ", ", "｜": " | "}


#: 这些字符串即使含中文也不该被短语替换（专名 / 公式 / 单位 / 标点片段）。
#: 运行时只做"整句精确匹配"时它们本来就不会命中；这里主要防自动组词误伤。
NO_AUTOFILL = (
    "Z = f·D/(2r)", "X 右 / Y 下 / Z 前", "sm_120", "cu128",
)

__all__ = ["SEED", "PUNCT", "NO_AUTOFILL"]
