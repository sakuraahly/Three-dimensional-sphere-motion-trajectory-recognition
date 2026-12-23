'use strict';

// Electron 工作台渲染层：路由 / 双语 / 模式 / 侧栏 / 启动器 /
// 真实查询 + 受控动作（相机 / 标定 / 录制 / 3D 重建）/ 真点击烟雾测试。

const DICT = {
  'zh-CN': {
    sideSubtitle: '三维轨迹识别工作台', filterNav: '筛选导航…',
    groupWorkspace: '工作空间', groupPipeline: '采集与重建', groupSystem: '系统',
    liveData: '真实数据 · 可执行任务', navOverview: '总览', navCameras: '相机',
    navRealtime: '实时预览', navCapture: '录制会话', navCalibration: '双目标定',
    navMono: '单目模式',
    navProfiles: '装置档案', navViewer3d: '3D 轨迹', navData: '数据管理',
    navConsole: '任务台', navSettings: '设置', crumbRoot: '工作台',
    searchGlobal: '搜索功能…', switchMode: '切换用户 / 开发者模式', switchModeNow: '切换模式',
    themeToggle: '切换深浅主题', collapseSidebar: '收起侧边栏', expandSidebar: '展开侧边栏',
    minimize: '最小化', maximize: '最大化 / 还原', close: '关闭', openLauncher: '打开启动器',
    eyebrowWorkspace: 'WORKSPACE',
    eyebrowPipeline: 'CAPTURE PIPELINE', eyebrowSystem: 'SYSTEM',
    overviewTitle: '工作台总览', overviewSubtitle: '查看运行条件、进入采集与重建流程。',
    refresh: '刷新', verifyCameras: '验证相机', statSession: '会话总数', runtime: '运行环境',
    quickStart: '快速开始', quickStartSub: '常用流程一键直达',
    quickCameraTitle: '连接相机', quickCameraDesc: '认出左右两路，绑定到角色',
    quickCaptureTitle: '双目录制', quickCaptureDesc: '左右同步，写好会话档案',
    quickCalibTitle: '双目标定', quickCalibDesc: '按装置档案分别标定',
    quick3dTitle: '3D 轨迹', quick3dDesc: '重建、平滑并回放轨迹',
    systemHealth: '运行条件', systemHealthSub: '权限、相机绑定与标定文件分别检查',
    sideFoot: '本地查询 · 按需执行',
    privHost: 'Electron 主进程', privWorker: 'Python 诊断进程',
    privUnknown: '权限未知', privAdmin: '管理员', privStandard: '普通权限', privLow: '低完整性',
    privRestart: '管理员重启', privRequesting: '等待 Windows 确认',
    privRestartFailed: '管理员重启失败',
    privImageLow: '当前程序文件带有低完整性标签。',
    privImageLowInherited: '当前程序文件继承了低完整性标签。',
    privImageUnknown: '无法读取当前程序文件的完整性标签。',
    privRestartLimited: '重启受限',
    privRestartImageLow: '重启目标带有低完整性标签，管理员启动仍会受限。',
    readinessCalib: '双目标定文件',
    readinessHint: '相机权限和出帧需要在相机页验证。绑定与标定文件状态只反映已读取的配置。',
    healthCapture: '相机绑定', healthStereo: '双目标定',
    taskQueue: '任务队列', taskQueueSub: '来自 logs/tasks 的真实记录',
    taskName: '任务', taskState: '状态', taskProgress: '用时', taskTime: '来源',
    recentSessions: '最近会话', recentSessionsSub: '按时间倒序',
    pageCamerasSub: '枚举设备、确认左右、写入角色绑定',
    pageRealtimeSub: '查看各个相机角色的实时画面',
    pageCaptureSub: '左右同步录制与会话目录', pageCalibSub: '用已拍图像对做真标定',
    pageMonoSub: '单目测距误差预算计算器与单目内参标定',
    pageProfilesSub: '管理多套双目装置的采集档、标定路径、相机绑定与单目内参',
    page3dSub: '读取真实 traj3d.json，或从会话重建', pageDataSub: '会话分组与导出',
    pageConsoleSub: '查看运行中与历史任务，跟踪实时日志尾部或中止任务',
    pageSettingsSub: '语言、模式与界面偏好', statusPrototype: 'Electron 工作台',
    connecting: '连接中…', connected: 'Python 已连接', notConnected: 'Python 未连接',
    querySessions: '会话', queryStatus: '运行环境', queryTasks: '任务', queryDiagnostics: '诊断',
    queryFresh: '最新', queryFailed: '失败', queryTimedOut: '超时', queryStale: '上次成功',
    toastLang: '语言已切换（已写入 config/language.txt）', toastModeDev: '开发者模式（已写入 config/run_mode.txt）',
    toastModeUser: '用户模式（已写入 config/run_mode.txt）', toastLogs: '打开日志目录',
    toastNoShell: '当前不是 Electron 宿主，桥不可用', toastRefreshed: '已从 Python 读取真实数据',
    toastBridgeFail: 'Python 桥未连接，显示上次缓存', toastSettingsFail: '写入 config/ 失败',
    stageStatus: '运行状态', stagePreview: '预览区', stageSessions: '会话浏览器',
    stageControl: '录制控制', stageRig: '装置档案', stageChecklist: '标定流程',
    stageTrajectory: '轨迹可视化', stageSelect: '选择会话', stageGroups: '分组统计',
    stageDetails: '会话详情', stageRuntime: '运行环境', stagePrefs: '界面偏好',
    notStarted: '未启动', noHardware: '实时预览不在这一层：它需要连续取帧与 Python 预览窗。',
    unbound: '未绑定', present: '已找到', missing: '缺失',
    sessionsFound: '段会话', frames: '帧', created: '创建时间', group: '分组', schema: '类型',
    stateDone: '完成', stateFailed: '失败', stateRunning: '运行中', stateUnknown: '状态未知',
    fromRegistry: '来自任务注册表', sessionTrend: '会话帧数分布', noSessions: '未找到会话目录',
    bridge: '查询桥', checkFailed: '检查失败', findings: '项发现', readOnly: '只读',
    retry: '重试', noDetail: '点上方会话查看元数据', stereo: '双目', mono: '单目',
    launcherEyebrow: 'LAUNCHER', launcherTitle: '配置这次的工作台',
    launcherSub: '选一种界面样式，再决定显示哪些功能。随时可从顶栏重新打开。',
    launcherStyles: '界面样式', launcherStylesSub: '主题、强调色与密度一起换',
    launcherModules: '功能组合', launcherModulesSub: '只显示这次要用的模块',
    launcherReset: '恢复默认', launcherEnter: '进入工作台', launcherSummary: '当前组合',
    styleIndustrial: '工业深色', styleIndustrialDesc: '石墨底 + 靛蓝强调，接近 Vivado 的密度',
    styleDeepsea: '深海', styleDeepseaDesc: '深海军蓝 + 青色，长时间看波形更安静',
    stylePaper: '纸白', stylePaperDesc: '浅色专业界面，适合投影与截图',
    styleContrast: '高对比', styleContrastDesc: '琥珀强调 + 紧凑密度，强光下更清楚',
    modulePresetFull: '全部', modulePresetCapture: '采集优先', modulePresetAnalysis: '分析优先',
    moduleOverview: '总览', moduleCameras: '相机', moduleRealtime: '实时检测',
    moduleCapture: '录制', moduleCalibration: '标定', moduleMono: '单目', moduleProfiles: '装置档案',
    moduleViewer3d: '3D', moduleData: '数据', moduleConsole: '任务台', moduleSettings: '设置',
    camDevice: '设备', camOrder: '序号', camName: '名称', camIdentity: '身份',
    camRole: '角色', camBindLeft: '绑为左', camBindRight: '绑为右', camBindMain: '绑为主',
    gentlHint: 'GenTL（工业相机）按 serial 绑定，没有 OpenCV 编号；插上相机后刷新即可看到',
    capBoardTitle: '拍标定板图',
    capBoardStage: '拍哪一段',
    capBoardTarget: '张数',
    capBoardStart: '开始拍图',
    capStage_left: '左（内参）',
    capStage_right: '右（内参）',
    capStage_ref: '参考段（双路同拍）',
    capStage_dual_b: '双板 B（右相机）',
    capStage_ref_pair: '参考对（双路各 3 张）',
    prevTitle: '实时预览', prevSub: '直接看真实画面，确认左右再绑定',
    prevStart: '开始预览', prevStop: '停止预览', prevSnap: '抓拍',
    prevNone: '选一台相机，再点「开始预览」', prevDevice: '相机',
    prevLive: '预览中', prevIdle: '已停止', prevUnbound: '这一路还没绑定相机',
    prevOpening: '正在打开相机（首次可能 3–20 秒）…',
    prevNote: '预览会占着相机：录制或标定前先停止预览，否则会报设备被占用。若一直打不开，用 Python 门厅的「相机设备」预览（同一条采集链路）。',
    prevSnapped: '已抓拍：', prevFail: '预览失败：', prevStopped: '预览已结束',
    prevErrTitle: '预览打不开', prevErrHint: '下一步', prevErrDismiss: '知道了（隐藏这条）',
    prevAccessDenied: '尝试打开相机时收到访问拒绝。检查 Windows 桌面应用的相机访问权限，并关闭正在使用相机的程序，再重试。',
    prevNeedRole: '这台相机还没绑定角色，因此没有实测过的采集索引（capture_index）。',
    prevNeedRoleNext: '先在左边「设备」里点「绑为左 / 右 / 主」，再回这里点「开始预览」。',
    prevNeedIdentify: '采集索引未实测：PnP 枚举位次不等于 cv2 的采集索引，程序不许拿它去猜。',
    prevNeedIdentifyNext: '跑一次 python apps/tools/cameras.py identify（目视确认画面）后可点「开始预览」。',
    camNone: '没有枚举到相机设备', camHint: '绑定写的是 config/cameras.json，与 Python 主线共用一份；换机后要重绑。',
    camBound: '当前绑定', camBindOk: '已写入绑定', camBindFail: '绑定失败', camIdentityHint: '用设备身份绑定，换 USB 口也不会串',
    recLabel: '标签', recDuration: '时长（秒）', recFps: '帧率', recWidth: '宽（空=自适应）',
    recHeight: '高（空=自适应）', recOptional: '留空表示交给后端', recStart: '开始录制',
    recStop: '停止任务', recPreflight: '前置检查', recParams: '录制参数', recLog: '任务日志',
    recNoLog: '任务开始后，这里会实时显示 Python 的原始输出。', recBlocked: '前置检查未通过，先处理下面的问题',
    recStarted: '任务已启动', recFinished: '任务结束', recFailed: '任务失败', recWaiting: '等待日志…',
    recHeadless: 'Electron 不弹 Python 预览窗；录制仍由 record_stereo.py 真跑。',
    monoTitle: '录制 · 单目', monoSub: '只用一台相机；走同一套预检 + 任务宿主',
    monoCamera: '相机（角色）', monoStart: '开始单目录制', monoBlocked: '单目预检未通过，先处理下面的问题',
    monoNeedCam: '没有可用的单目相机：先在「相机」页把一台设备绑为 main，或在上面直接选一台设备。',
    monoDirect: '直接指定设备（可选，覆盖角色）', monoCheck: '单目预检', monoNoMain: 'main 角色未绑定',
    monoHeadless: 'Electron 不弹 Python 预览窗；录制仍由 record_mono.py 真跑。',
    capModeTitle: '录制哪一路',
    capModeHint: '先选单目还是双目，下面只显示这一套参数 —— 不再三块面板并列。',
    capModeStereoS: '双目', capModeStereoSub: '两台相机同时录，用于三维重建',
    capModeMonoS: '单目', capModeMonoSub: '一台相机，只出像素轨迹',
    rigCheckTitle: '装置检查 / 标定复检',
    rigCheckSub: '标准流程里绕不开的两步：先确认两路都看得见棋盘，标完再复检装置有没有被碰动。',
    rigCheckStart: '检查装置（拍 8 秒）',
    verifyTitle: '复检标定',
    verifyStart: '开始复检',
    rigNeedsCam: '这两步要真开相机拍棋盘，不像离线标定只读图片。',
    calPairs: '标定图像对', calPairCount: '对', calCols: '列（内角点）', calRows: '行（内角点）',
    calSquare: '方格边长（mm）', calForce: '质量不过也强制保存', calStart: '开始标定',
    calQualityHint: '少于 20 对时只能验证通路，不建议出正式数据。', calSelectPair: '选择一组图像',
    calNoPairs: 'data/calib_pairs 下没有图像对', calOffline: '离线标定只读图片，不需要相机在线。',
    calOverwrite: '标定成功后写入 config/stereo_calibration.*：当前标定会被替换。',
    tdSelect: '选择双目会话', tdLoad: '加载轨迹', tdRebuild: '重建', tdPoints: '点',
    tdMatched: '匹配帧', tdBaseline: '基线', tdNoTraj: '这段会话还没有 derived/traj3d.json，点「重建」跑一次。',
    tdLoading: '读取轨迹…', tdSession: '会话', tdCloudHint: '拖拽旋转 · 滚轮缩放', tdRebuildStarted: '重建任务已启动',
    tdNoStereo: '没有可用的双目会话', tdCloudSize: '采样点',
    taskExit: '退出码', taskStopped: '任务已停止', taskStopFail: '停止失败', devOnly: '仅开发者可见',
    recordTitle: '录制 · 双目', calibrateTitle: '标定 · 双目', rebuildTitle: '三维重建',
    checkOk: '通过', checkBad: '未通过', openLauncherHint: '重新选择样式与功能组合',
    styleCustom: '自定义', settingsStyle: '当前样式', settingsModules: '已启用模块',
    bindStereo: '到「相机」页把两台设备分别绑定为 left / right',
    bindMain: '到「相机」页绑定 main；或在参数里直接给相机索引（换机会漂）',
    stopRecording: '先停掉正在跑的录制，两台相机不能被两条命令同时打开',
    pairMin: '至少 4 对才能解；正式标定建议 ≥20 对',
    pairQuality: '少于 20 对时姿态覆盖不足，结果只能验证通路，不建议出正式数据',
    calibBusy: '标定会写同一份结果文件，不能并发',
    pickPair: '先在标定页选择一组左右图像',
    calibOffline: '图是从哪套装置拍的，自己确认一下；换装置后旧图不能复用',
    pickSession: '在 3D 页选择一个双目会话',
    sessionVideo: '重建需要一段双目录制会话；单目会话没有三维',
    rebuildBusy: '重建会写同一个 derived/，不能并发',
    positiveNumber: '这一项必须是正数；留空表示交给后端默认',
    boardSpec: '板规格必须是合法数字：列/行 2–40，方格边长 >0 mm',
    distinctCameras: '左、右不能绑同一台设备；两路必须是物理上不同的相机',
  },
  'en-US': {
    sideSubtitle: '3D trajectory workspace', filterNav: 'Filter navigation…',
    groupWorkspace: 'WORKSPACE', groupPipeline: 'CAPTURE & RECONSTRUCTION', groupSystem: 'SYSTEM',
    liveData: 'REAL DATA · ACTION BRIDGE', navOverview: 'Overview', navCameras: 'Cameras',
    navRealtime: 'Live preview', navCapture: 'Recording', navCalibration: 'Stereo calibration',
    navMono: 'Mono Mode',
    navProfiles: 'Rig Profiles', navViewer3d: '3D trajectory', navData: 'Data manager',
    navConsole: 'Task Console', navSettings: 'Settings', crumbRoot: 'Workspace',
    searchGlobal: 'Search actions…', switchMode: 'Switch user / developer mode', switchModeNow: 'Switch mode',
    themeToggle: 'Toggle light / dark theme', collapseSidebar: 'Collapse sidebar', expandSidebar: 'Expand sidebar',
    minimize: 'Minimize', maximize: 'Maximize / restore', close: 'Close', openLauncher: 'Open launcher',
    eyebrowWorkspace: 'WORKSPACE',
    eyebrowPipeline: 'CAPTURE PIPELINE', eyebrowSystem: 'SYSTEM',
    overviewTitle: 'Workspace overview', overviewSubtitle: 'Check run conditions and open capture or reconstruction.',
    refresh: 'Refresh', verifyCameras: 'Check cameras', statSession: 'Sessions', runtime: 'Runtime',
    quickStart: 'Quick start', quickStartSub: 'One click to the usual workflows',
    quickCameraTitle: 'Connect cameras', quickCameraDesc: 'Identify both lenses and bind roles',
    quickCaptureTitle: 'Stereo recording', quickCaptureDesc: 'Synced left / right with a session record',
    quickCalibTitle: 'Stereo calibration', quickCalibDesc: 'Calibrate from captured pairs',
    quick3dTitle: '3D trajectory', quick3dDesc: 'Reconstruct, smooth and replay motion',
    systemHealth: 'Run conditions', systemHealthSub: 'Process permissions, camera bindings and calibration files are checked separately',
    sideFoot: 'Local queries and tasks',
    privHost: 'Electron host', privWorker: 'Python diagnostic process',
    privUnknown: 'Permissions unknown', privAdmin: 'Administrator', privStandard: 'Standard access', privLow: 'Low integrity',
    privRestart: 'Restart as admin', privRequesting: 'Waiting for Windows',
    privRestartFailed: 'Administrator restart failed',
    privImageLow: 'This executable has a low integrity label.',
    privImageLowInherited: 'This executable inherited a low integrity label.',
    privImageUnknown: 'The executable integrity label could not be read.',
    privRestartLimited: 'Restart limited',
    privRestartImageLow: 'The restart target has a low integrity label, which would still apply after elevation.',
    readinessCalib: 'Stereo calibration file',
    readinessHint: 'Test frame access on the Cameras page. The binding and calibration rows show the configuration read from disk.',
    healthCapture: 'Camera binding', healthStereo: 'Stereo calibration',
    taskQueue: 'Task queue', taskQueueSub: 'Real records from logs/tasks',
    taskName: 'Task', taskState: 'State', taskProgress: 'Elapsed', taskTime: 'Source',
    recentSessions: 'Recent sessions', recentSessionsSub: 'Newest first',
    pageCamerasSub: 'Enumerate devices, identify left / right, write role binding',
    pageRealtimeSub: 'View camera feeds for the assigned roles',
    pageCaptureSub: 'Synchronized recording and session folders', pageCalibSub: 'Calibrate from captured image pairs',
    pageMonoSub: 'Mono depth error budget calculator and mono intrinsics calibration',
    pageProfilesSub: 'Manage capture settings, calibration paths, camera bindings and intrinsics',
    page3dSub: 'Read a real traj3d.json, or reconstruct from a session', pageDataSub: 'Session groups and exports',
    pageConsoleSub: 'Monitor running tasks and history, inspect live logs or stop tasks',
    pageSettingsSub: 'Language, mode and shell preferences', statusPrototype: 'Electron workspace',
    connecting: 'Connecting…', connected: 'Python connected', notConnected: 'Python not connected',
    querySessions: 'sessions', queryStatus: 'runtime', queryTasks: 'tasks', queryDiagnostics: 'diagnostics',
    queryFresh: 'fresh', queryFailed: 'failed', queryTimedOut: 'timed out', queryStale: 'last success',
    toastLang: 'Language switched (written to config/language.txt)', toastModeDev: 'Developer mode (written to config/run_mode.txt)',
    toastModeUser: 'User mode (written to config/run_mode.txt)', toastLogs: 'Open log directory',
    toastNoShell: 'Not running in Electron; shell bridge unavailable', toastRefreshed: 'Live data reloaded from Python',
    toastBridgeFail: 'Python bridge unavailable; showing cached data', toastSettingsFail: 'Could not write config/',
    stageStatus: 'Runtime status', stagePreview: 'Preview', stageSessions: 'Session browser',
    stageControl: 'Recording control', stageRig: 'Rig profiles', stageChecklist: 'Calibration workflow',
    stageTrajectory: 'Trajectory view', stageSelect: 'Select session', stageGroups: 'Groups',
    stageDetails: 'Session details', stageRuntime: 'Runtime', stagePrefs: 'Preferences',
    notStarted: 'NOT STARTED', noHardware: 'Live preview is not in this layer: it needs continuous frames and the Python preview window.',
    unbound: 'UNBOUND', present: 'Found', missing: 'Missing',
    sessionsFound: 'sessions', frames: 'frames', created: 'Created', group: 'Group', schema: 'Schema',
    stateDone: 'Done', stateFailed: 'Failed', stateRunning: 'Running', stateUnknown: 'Unknown',
    fromRegistry: 'From task registry', sessionTrend: 'Frame count by session', noSessions: 'No session directories found',
    bridge: 'Bridge', checkFailed: 'check failed', findings: 'finding(s)', readOnly: 'READ ONLY',
    retry: 'Retry', noDetail: 'Select a session above to see metadata', stereo: 'stereo', mono: 'mono',
    launcherEyebrow: 'LAUNCHER', launcherTitle: 'Configure this workspace',
    launcherSub: 'Pick a style, then choose which modules to show. Reopen it any time from the top bar.',
    launcherStyles: 'Interface style', launcherStylesSub: 'Theme, accent and density move together',
    launcherModules: 'Feature set', launcherModulesSub: 'Only show the modules you need',
    launcherReset: 'Reset', launcherEnter: 'Enter workspace', launcherSummary: 'Current set',
    styleIndustrial: 'Industrial dark', styleIndustrialDesc: 'Graphite + indigo, close to Vivado density',
    styleDeepsea: 'Deep sea', styleDeepseaDesc: 'Navy + cyan, calmer for long sessions',
    stylePaper: 'Paper', stylePaperDesc: 'Light professional UI for projection and screenshots',
    styleContrast: 'High contrast', styleContrastDesc: 'Amber accent + compact density, readable in bright rooms',
    modulePresetFull: 'All', modulePresetCapture: 'Capture first', modulePresetAnalysis: 'Analysis first',
    moduleOverview: 'Overview', moduleCameras: 'Cameras', moduleRealtime: 'Real-time',
    moduleCapture: 'Recording', moduleCalibration: 'Calibration', moduleMono: 'Mono', moduleProfiles: 'Rig Profiles',
    moduleViewer3d: '3D', moduleData: 'Data', moduleConsole: 'Task Console', moduleSettings: 'Settings',
    camDevice: 'Device', camOrder: '#', camName: 'Name', camIdentity: 'Identity',
    camRole: 'Role', camBindLeft: 'Bind left', camBindRight: 'Bind right', camBindMain: 'Bind main',
    gentlHint: 'GenTL (industrial) cameras bind by serial and have no OpenCV index; refresh after plugging one in',
    capBoardTitle: 'Capture calibration board',
    capBoardStage: 'Stage',
    capBoardTarget: 'Frames',
    capBoardStart: 'Start capture',
    capStage_left: 'Left (intrinsics)',
    capStage_right: 'Right (intrinsics)',
    capStage_ref: 'Reference (both at once)',
    capStage_dual_b: 'Dual-board B (right cam)',
    capStage_ref_pair: 'Reference pair (3 each)',
    prevTitle: 'Live preview', prevSub: 'See the real frame before binding roles',
    prevStart: 'Start preview', prevStop: 'Stop preview', prevSnap: 'Snapshot',
    prevNone: 'Pick a camera, then Start preview', prevDevice: 'Camera',
    prevLive: 'LIVE', prevIdle: 'stopped', prevUnbound: 'No camera bound to this slot',
    prevOpening: 'Opening the camera (first time can take 3–20 s)…',
    prevNote: 'Preview holds the camera: stop it before recording or calibrating. If it never opens, use the Python launcher\'s camera manager (same capture path).',
    prevSnapped: 'Snapshot saved:', prevFail: 'Preview failed:', prevStopped: 'Preview ended',
    prevErrTitle: 'Preview could not open the camera', prevErrHint: 'Next step', prevErrDismiss: 'Dismiss',
    prevAccessDenied: 'A camera open attempt was denied. Check Windows camera access for desktop apps, close other apps using the camera, then retry.',
    prevNeedRole: 'This camera is not bound to a role, so it has no verified capture index.',
    prevNeedRoleNext: 'Bind it as left / right / main under Devices, then press Start preview again.',
    prevNeedIdentify: 'The capture index has not been measured; a PnP order is not a cv2 capture index and is never guessed.',
    prevNeedIdentifyNext: 'Run python apps/tools/cameras.py identify once (confirm the frame), then press Start preview.',
    camNone: 'No camera devices found', camHint: 'Binding writes config/cameras.json, shared with the Python GUI; rebind after moving hardware.',
    camBound: 'Bound roles', camBindOk: 'Binding written', camBindFail: 'Binding failed', camIdentityHint: 'Bind by identity so USB ports do not matter',
    recLabel: 'Label', recDuration: 'Duration (s)', recFps: 'FPS', recWidth: 'Width (empty = auto)',
    recHeight: 'Height (empty = auto)', recOptional: 'Empty means the backend decides', recStart: 'Start recording',
    recStop: 'Stop task', recPreflight: 'Preflight', recParams: 'Recording parameters', recLog: 'Task log',
    recNoLog: 'Once a task starts, the raw Python output streams here.', recBlocked: 'Preflight failed; fix the items below first',
    recStarted: 'Task started', recFinished: 'Task finished', recFailed: 'Task failed', recWaiting: 'Waiting for output…',
    recHeadless: 'Electron does not open a Python preview window; record_stereo.py still does the real work.',
    monoTitle: 'Recording · mono', monoSub: 'One camera only; same preflight and task host',
    monoCamera: 'Camera (role)', monoStart: 'Start mono recording', monoBlocked: 'Mono preflight failed; fix the items below first',
    monoNeedCam: 'No mono camera available: bind a device as main on the Cameras page, or pick one above.',
    monoDirect: 'Explicit device (optional, overrides the role)', monoCheck: 'Mono preflight', monoNoMain: 'main role not bound',
    monoHeadless: 'Electron does not open a Python preview window; record_mono.py still does the real work.',
    capModeTitle: 'Which path to record',
    capModeHint: 'Pick mono or stereo first; only that set of parameters is shown.',
    capModeStereoS: 'Stereo', capModeStereoSub: 'Two cameras at once, for 3D reconstruction',
    capModeMonoS: 'Mono', capModeMonoSub: 'One camera, pixel trajectory only',
    rigCheckTitle: 'Rig check / Calibration verify',
    rigCheckSub: 'The two steps the standard flow cannot skip: confirm both views see the board, then re-verify the rig after calibrating.',
    rigCheckStart: 'Check rig (8 s capture)',
    verifyTitle: 'Verify calibration',
    verifyStart: 'Start verify',
    rigNeedsCam: 'These two open the cameras for real; offline calibration only reads images.',
    calPairs: 'Calibration pairs', calPairCount: 'pairs', calCols: 'Cols (inner corners)', calRows: 'Rows (inner corners)',
    calSquare: 'Square size (mm)', calForce: 'Force save even if quality fails', calStart: 'Start calibration',
    calQualityHint: 'Below 20 pairs only proves the path works; not for production data.', calSelectPair: 'Select a pair',
    calNoPairs: 'No image pairs under data/calib_pairs', calOffline: 'Offline calibration reads images; cameras do not need to be online.',
    calOverwrite: 'On success it overwrites config/stereo_calibration.*: the current calibration is replaced.',
    tdSelect: 'Select stereo session', tdLoad: 'Load trajectory', tdRebuild: 'Reconstruct', tdPoints: 'points',
    tdMatched: 'Matched frames', tdBaseline: 'Baseline', tdNoTraj: 'This session has no derived/traj3d.json yet. Run “Reconstruct”.',
    tdLoading: 'Reading trajectory…', tdSession: 'Session', tdCloudHint: 'Drag to rotate · wheel to zoom', tdRebuildStarted: 'Reconstruction started',
    tdNoStereo: 'No stereo sessions available', tdCloudSize: 'Sampled points',
    taskExit: 'exit code', taskStopped: 'Task stopped', taskStopFail: 'Stop failed', devOnly: 'developer only',
    recordTitle: 'Recording · stereo', calibrateTitle: 'Calibration · stereo', rebuildTitle: '3D reconstruction',
    checkOk: 'pass', checkBad: 'fail', openLauncherHint: 'Choose style and feature set again',
    styleCustom: 'Custom', settingsStyle: 'Current style', settingsModules: 'Enabled modules',
    bindStereo: 'Bind two devices as left / right on the Cameras page',
    bindMain: 'Bind the main role on the Cameras page, or pass an explicit camera index',
    stopRecording: 'Stop the running recording first; two commands cannot open the same cameras',
    pairMin: 'At least 4 pairs are needed; 20+ for a real calibration',
    pairQuality: 'Below 20 pairs the pose coverage is too thin for production data',
    calibBusy: 'Calibration writes one result file; it cannot run concurrently',
    pickPair: 'Select a left/right image pair first',
    calibOffline: 'Confirm which rig produced these images; old pairs cannot be reused after moving hardware',
    pickSession: 'Pick a stereo session on the 3D page',
    sessionVideo: 'Reconstruction needs a stereo recording; mono sessions have no 3D',
    rebuildBusy: 'Reconstruction writes the same derived/ folder; it cannot run concurrently',
    positiveNumber: 'This must be a positive number; leave it empty to use the backend default',
    boardSpec: 'Board spec must be numeric: cols/rows 2–40, square > 0 mm',
    distinctCameras: 'Left and right cannot be the same device; they must be physically different cameras',
  },
};

const NAV_KEYS = {
  overview: 'navOverview', cameras: 'navCameras', realtime: 'navRealtime',
  capture: 'navCapture', calibration: 'navCalibration', mono: 'navMono',
  profiles: 'navProfiles', viewer3d: 'navViewer3d', data: 'navData',
  console: 'navConsole', settings: 'navSettings',
  stereo: 'navCalibration', help: 'navSettings',
};
const MODULES = [
  'overview', 'cameras', 'realtime', 'capture', 'calibration', 'mono',
  'profiles', 'viewer3d', 'data', 'console', 'settings',
];
const MODULE_KEYS = {
  overview: 'moduleOverview', cameras: 'moduleCameras', realtime: 'moduleRealtime',
  capture: 'moduleCapture', calibration: 'moduleCalibration', mono: 'moduleMono',
  profiles: 'moduleProfiles', viewer3d: 'moduleViewer3d', data: 'moduleData',
  console: 'moduleConsole', settings: 'moduleSettings',
};
const MODULE_ICONS = {
  overview: '#i-grid', cameras: '#i-camera', realtime: '#i-activity', capture: '#i-record',
  calibration: '#i-target', mono: '#i-mono', profiles: '#i-layers', viewer3d: '#i-cube',
  data: '#i-database', console: '#i-terminal', settings: '#i-sliders',
};
const STYLES = {
  industrial: { theme: 'dark', accent: 'indigo', density: 'comfortable' },
  deepsea: { theme: 'dark', accent: 'cyan', density: 'comfortable' },
  paper: { theme: 'light', accent: 'indigo', density: 'comfortable' },
  contrast: { theme: 'dark', accent: 'amber', density: 'compact' },
};
const STYLE_CARDS = ['industrial', 'deepsea', 'paper', 'contrast'];

const state = {
  lang: 'en-US', mode: 'user', nav: 'overview', info: null,
  data: { sessions: null, status: null, tasks: null, diagnostics: null },
  connected: false, loading: false,
  profile: { preset: 'industrial', modules: [...MODULES] },
  launch: { preset: 'industrial', modules: new Set(MODULES) },
  booted: false, launcherMandatory: true,
  cameras: null, pairs: null,
  preflight: {},
  record: { label: '', duration: '10', fps: '', width: '', height: '' },
  // 录制页先选一路（stereo / mono），只渲染那一路的参数。
  // 与 Tk 的两个独立模式窗同一语义：模式是"你进的是哪条路"，不是并存的下拉框。
  captureMode: 'stereo',
  mono: { camera: 'main', device: '' },
  // stage / capTarget 是「拍标定板图」用的（2026-11-29 新增）。
  // 板规格 cols/rows/square 与标定共用 —— 两处不同是最难查的错。
  calib: { pair: '', cols: '8', rows: '5', square: '25', force: false,
           stage: 'left', capTarget: '20' },
  task: null,
  traj: null, trajSession: '', view: { yaw: 0.7, pitch: -0.35, zoom: 1 },
  lib: null,
  // 预览：active=这个 slot 是否在跑，frames=最近一帧 dataURL，info=分辨率。
  preview: { active: {}, frames: {}, info: {}, errors: {}, status: {} },
};

// S10-A：外壳偏好写盘闸门。init() 读完 shell_prefs.json 才放行，
// 避免启动过程把默认值回写成"用户偏好"。
let shellPrefsReady = false;
let restoredShellPrefs = null;
function persistShellPrefs() {
  if (!shellPrefsReady || !window.shell || !window.shell.writeShellPrefs) return;
  // 失败不阻断本次会话：配置写不进去也要让用户能继续操作。
  void window.shell.writeShellPrefs({
    theme: $('#app').dataset.theme,
    preset: state.profile.preset,
    sidebarCollapsed: $('#app').classList.contains('sidebar-collapsed'),
    enabledModules: state.profile.modules.slice(),
  }).catch(() => { /* 写不进去不阻断本次会话 */ });
}

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));
const t = (key) => (DICT[state.lang] && DICT[state.lang][key]) || DICT['en-US'][key] || key;
const esc = (value) => String(value ?? '').replace(/[&<>"']/g,
  (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));

function applyI18n() {
  document.documentElement.lang = state.lang;
  $$('[data-i18n]').forEach((el) => { el.textContent = t(el.dataset.i18n); });
  $$('[data-i18n-placeholder]').forEach((el) => {
    el.placeholder = t(el.dataset.i18nPlaceholder);
  });
  $$('[data-i18n-title]').forEach((el) => { el.title = t(el.dataset.i18nTitle); });
}

let toastTimer = null;
function toast(message) {
  const el = $('#toast');
  el.textContent = message;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 2800);
}

// navigate('help') 会异步重载帮助词条并重建 #help-search；记下这次 load，
// 让 Ctrl+/ 能在重绘完成后再聚焦，而不是抓住马上被替换掉的旧输入框。
let helpLoadPromise = null;

function navigate(page) {
  if (!NAV_KEYS[page] || !$(`.page[data-page="${page}"]`)) return;
  const prev = state.nav;
  state.nav = page;
  $$('.page').forEach((p) => p.classList.toggle('active', p.dataset.page === page));
  $$('[data-nav]').forEach((b) => b.classList.toggle('active', b.dataset.nav === page));
  $('#crumb-current').dataset.i18n = NAV_KEYS[page];
  applyI18n();
  paintStatusStyle();
  $('#content').scrollTop = 0;
  if (prev === 'console' && page !== 'console' && window.Views && window.Views.console) {
    window.Views.console.deactivate();
  }
  if (prev === 'viewer3d' && page !== 'viewer3d' && window.Views && window.Views.viewer3d) {
    window.Views.viewer3d.deactivate();
  }
  if (prev === 'data' && page !== 'data' && window.Views && window.Views.data) {
    window.Views.data.deactivate();
  }
  // 其余有在途 RPC / 预览资源的视图同样按可见生命周期收尾。
  if (prev === 'mono' && page !== 'mono' && window.Views?.mono) {
    window.Views.mono.deactivate();
  }
  if (prev === 'help' && page !== 'help' && window.Views?.help) {
    window.Views.help.deactivate();
  }
  if (prev === 'profiles' && page !== 'profiles' && window.Views?.profiles) {
    window.Views.profiles.deactivate();
  }
  if (prev === 'calibration' && page !== 'calibration' && window.Views?.calibrationD90) {
    window.Views.calibrationD90.deactivate();
  }
  if (page === 'calibration' && window.Views?.calibrationD90) {
    window.Views.calibrationD90.activate();
  }
  if (page === 'profiles' && state.booted && window.Views && window.Views.profiles) {
    void window.Views.profiles.load(true);
  }
  if (page === 'console' && state.booted && window.Views && window.Views.console) {
    window.Views.console.activate();
  }
  if (page === 'data' && window.Views && window.Views.data) {
    window.Views.data.activate();
  }
  if (page === 'mono' && window.Views && window.Views.mono) {
    window.Views.mono.activate();
  }
  // S4-A：相机 view 与 console/data/viewer3d 一样有可见生命周期，离开即释放
  // 它占用的预览进程，进入时补一次数据快照。
  if (prev === 'cameras' && page !== 'cameras' && window.Views && window.Views.cameras) {
    window.Views.cameras.deactivate();
  }
  if (page === 'cameras' && window.Views && window.Views.cameras) {
    window.Views.cameras.activate();
  }
  if (page === 'help' && window.Views?.help) {
    helpLoadPromise = window.Views.help.load();
  }
  if (page === 'viewer3d') {
    if (window.Views && window.Views.viewer3d) window.Views.viewer3d.activate();
    else requestAnimationFrame(drawCloud);
    // 首屏只有轻量会话（无点数）。进入三维页再异步取一次完整点数并按 rel 合并，
    // 主线程不阻塞；并发/迟到/失败由 loadSessionPoints 内部把关。
    void loadSessionPoints();
  }
  // 预览会占着相机：离开对应页面就收掉，别让用户去录制时撞"设备被占用"。
  if (page === 'realtime' && previewActive('cameras')) void stopPreview('cameras');
  if (page === 'cameras') {
    ['left', 'right', 'main'].forEach((slot) => {
      if (previewActive(slot)) void stopPreview(slot);
    });
  }
  // 首次进入就给出前置检查结论，而不是让用户先点一次「重试」。
  if (page === 'capture' && !state.preflight['record-stereo']
      && state.booted) void refreshChecks('record-stereo', recordParams());
  if (page === 'calibration' && !state.preflight['calibrate-stereo']
      && state.booted) void refreshChecks('calibrate-stereo', calibParams());
  // `preview:stopAll` 原来是个**死通道**：preload 暴露、主进程实现，
  // 渲染层从不调用。它唯一不可替代的用处是"不按 slot 名逐个停"——
  // 收尾时兜掉所有 slot（含渲染层已经忘记名字的）。所以给它真实调用点：
  // 离开相机/实时页时统一清一次，保证不会有个孤儿进程一直占着相机。
  if (page !== 'cameras' && page !== 'realtime') void stopAllPreviews();
}

async function stopAllPreviews() {
  const busy = ['cameras', 'left', 'right', 'main'].some((slot) =>
    state.preview.active[slot] || state.preview.frames[slot]);
  if (!busy) return;                      // 什么都没开就别白跑一遍 IPC + 重绘
  if (window.shell && window.shell.previewStopAll) {
    try {
      await window.shell.previewStopAll();
    } catch {
      // 主进程不在/已退出：本地状态照样清掉，别让界面停留在"预览中"。
    }
  }
  ['cameras', 'left', 'right', 'main'].forEach((slot) => {
    state.preview.active[slot] = null;
    setPreviewFrame(slot);
    state.preview.info[slot] = '';
    if (state.preview.status[slot] !== 'error') state.preview.status[slot] = '';
    paintPreview(slot);
  });
  renderStages();
}

function paintStatusStyle() {
  const el = $('#status-style');
  if (!el) return;
  const preset = state.profile.preset;
  const styleName = t(`style${preset.charAt(0).toUpperCase()}${preset.slice(1)}`);
  el.textContent = `${t('statusPrototype')} · ${styleName}`;
}

// 语言与模式都要**写盘**，否则关掉再开回到默认（用户原话"这个按钮没用"）。
// 只写自己那一份文件（config/language.txt / config/run_mode.txt），主进程
// 再校验一遍取值白名单，原子写；写不进去也不阻断本次会话生效。
let settingPending = {};
async function persistSetting(key, value) {
  if (!window.shell || !window.shell.saveSetting) return { ok: false, reason: 'no bridge' };
  if (settingPending[key] === value) return { ok: true, skipped: true };
  settingPending[key] = value;
  try {
    const result = await window.shell.saveSetting(key, value);
    if (!result || !result.ok) {
      // 失败也要说清原因，不许"点了没反应"。
      toast(`${t('toastSettingsFail')}: ${(result && result.error) || 'unknown'}`);
      return { ok: false, error: (result && result.error) || 'unknown' };
    }
    return result;
  } catch (error) {
    toast(`${t('toastSettingsFail')}: ${String(error && error.message || error)}`);
    return { ok: false, error: String(error && error.message || error) };
  }
}

function setLang(lang, quiet = false) {
  if (!DICT[lang]) return;
  state.lang = lang;
  // 先落盘再重绘：重绘万一抛错（缺 DOM 节点 / 渲染异常），用户的选择也
  // 不该丢 —— 反过来写就是"界面变了但配置没写"。
  if (!quiet) void persistSetting('language', lang);
  $$('#lang-switch button, #settings-lang button').forEach((b) => {
    b.classList.toggle('active', b.dataset.lang === lang);
  });
  applyI18n();
  paintStatusStyle();
  renderAll();
  renderLauncher();
  if (!quiet) toast(`${t('toastLang')} · ${lang}`);
}

function setMode(mode, quiet = false) {
  state.mode = mode === 'developer' ? 'developer' : 'user';
  if (!quiet) void persistSetting('mode', state.mode);
  const developer = state.mode === 'developer';
  $('#mode-chip').classList.toggle('developer', developer);
  $('#mode-label').textContent = developer ? 'DEV' : 'USER';
  $('#dev-panel').hidden = !developer;
  $('#dev-mode').textContent = state.mode;
  renderPrivilege();
  renderAll();
  // 切到开发者模式时补拉一次诊断 —— 启动时用户模式没拉（省那 120 秒），
  // 现在切过来面板是空的，不补会让人以为"诊断坏了"。
  // 只在**已经进入工作台**之后补（启动器还开着时不必跑）。
  if (developer && state.booted) maybeLoadDiagnostics();
  if (!quiet) toast(developer ? t('toastModeDev') : t('toastModeUser'));
}

function setTheme(theme) {
  $('#app').dataset.theme = theme;
  const icon = theme === 'dark' ? '#i-sun' : '#i-moon';
  $('#rail-theme use').setAttribute('href', icon);
  $('#top-theme use').setAttribute('href', icon);
}

function setConnection(ok, message = '') {
  state.connected = ok;
  $('#conn-dot').classList.toggle('off', !ok);
  $('#conn-dot').classList.toggle('busy', state.loading);
  $('#conn-text').textContent = message || t(ok ? 'connected' : 'notConnected');
}

// ---------- 启动器与界面组合 ----------
function applyStyle(style) {
  $('#app').dataset.theme = style.theme;
  $('#app').dataset.accent = style.accent;
  $('#app').dataset.density = style.density;
  setTheme(style.theme);
}

function applyProfile(profile, { persist = false } = {}) {
  const preset = STYLES[profile.preset] ? profile.preset : 'industrial';
  const modules = Array.isArray(profile.modules)
    ? profile.modules.filter((name) => MODULES.includes(name)) : [...MODULES];
  state.profile = { preset, modules: modules.length ? modules : [...MODULES] };
  applyStyle(STYLES[preset]);
  document.body.dataset.preset = preset;
  $$('[data-nav]').forEach((el) => {
    el.hidden = !state.profile.modules.includes(el.dataset.nav);
  });
  paintStatusStyle();
  if (!state.profile.modules.includes(state.nav)) navigate('overview');
  if (state.booted) renderAll();
  if (persist) { void saveProfile(); persistShellPrefs(); }
}

async function saveProfile() {
  const payload = { preset: state.profile.preset, modules: state.profile.modules };
  if (!window.shell || !window.shell.saveProfile) return;
  try {
    await window.shell.saveProfile(payload);
  } catch {
    // 写不进去也不阻断使用：本次会话仍然按选择生效。
  }
}

function renderLauncher() {
  const grid = $('#style-grid');
  if (grid) {
    grid.innerHTML = STYLE_CARDS.map((id) => {
      const key = `style${id.charAt(0).toUpperCase()}${id.slice(1)}`;
      const desc = `${key}Desc`;
      return `<button class="style-card ${state.launch.preset === id ? 'active' : ''}"
        data-style="${id}">
        <span class="style-swatch ${id}"></span>
        <strong>${esc(t(key))}</strong>
        <small>${esc(t(desc))}</small>
        <i class="style-check"><svg><use href="#i-check"/></svg></i>
      </button>`;
    }).join('');
  }
  const modules = $('#module-grid');
  if (modules) {
    modules.innerHTML = MODULES.map((name) => `<button class="module-chip
      ${state.launch.modules.has(name) ? 'active' : ''}" data-module="${name}">
      <svg><use href="${MODULE_ICONS[name]}"/></svg>
      <span>${esc(t(MODULE_KEYS[name]))}</span>
      <i class="module-check"><svg><use href="#i-check"/></svg></i>
    </button>`).join('');
  }
  const summary = $('#launcher-summary');
  if (summary) {
    const styleName = t(`style${state.launch.preset.charAt(0).toUpperCase()}${state.launch.preset.slice(1)}`);
    summary.textContent = `${t('launcherSummary')} · ${styleName} · ${state.launch.modules.size}/${MODULES.length}`;
  }
  $('#launcher-close').hidden = state.launcherMandatory;
}

function openLauncher() {
  state.launch.preset = state.profile.preset;
  state.launch.modules = new Set(state.profile.modules);
  state.launcherMandatory = !state.booted;
  renderLauncher();
  applyStyle(STYLES[state.launch.preset]);
  $('#launcher').hidden = false;
}

function closeLauncher() {
  $('#launcher').hidden = true;
  applyProfile(state.profile);
}

async function enterWorkspace() {
  const modules = MODULES.filter((name) => state.launch.modules.has(name));
  state.profile = { preset: state.launch.preset, modules: modules.length ? modules : [...MODULES] };
  await saveProfile();
  $('#launcher').hidden = true;
  applyProfile(state.profile);
  persistShellPrefs();
  if (!state.booted) {
    state.booted = true;
    state.launcherMandatory = false;
    void loadAll(true, false);
    // 2026-11-29：诊断**只在开发者模式跑**。
    //
    // 以前无条件 `loadDiagnostics()` —— 那个命令在主进程里是 120 秒超时的
    // `check_standards` + `i18n_guard`（`main.js` 的 `PY_DIAG_TIMEOUT_MS`），
    // 而用户模式把结果藏起来就等于**白花一次长任务**，还占着 CPU。
    // 这与 Tk 主线的语义也对不上：那边用户模式根本不跑自检
    //（`apps/_gui_app.py` 里 `if policy.developer: app.after(600, ...)`）。
    // 两个前端共用同一个 `config/run_mode.txt`，行为必须一致。
    maybeLoadDiagnostics();
    void loadCameras();
    void loadPairs();
  }
}

/**
 * 只有开发者模式才拉诊断（用户模式跳过那 120 秒的子进程）。
 *
 * 切到开发者模式时也会由 `setMode()` 调一次 —— 否则用户切过去看到的是空面板，
 * 会以为"诊断坏了"。
 */
function maybeLoadDiagnostics() {
  if (!state.mode || state.mode !== 'developer') return;
  void loadDiagnostics();
}

// ---------- 桥 ----------
async function query(command) {
  if (!window.shell || !window.shell.query) {
    return { ok: false, error: t('toastNoShell') };
  }
  try {
    const result = await window.shell.query(command);
    return result && typeof result === 'object'
      ? result : { ok: false, error: 'empty bridge response' };
  } catch (error) {
    return { ok: false, error: String(error && error.message || error) };
  }
}

async function call(command, args = {}) {
  if (!window.shell || !window.shell.call) {
    return { ok: false, error: t('toastNoShell') };
  }
  try {
    const result = await window.shell.call(command, args);
    return result && typeof result === 'object'
      ? result : { ok: false, error: 'empty bridge response' };
  } catch (error) {
    return { ok: false, error: String(error && error.message || error) };
  }
}

const DAEMON_QUERY_MAP = {
  status: 'system.status',
  sessions: 'session.list',
  tasks: 'task.list',
};
// 首屏只要轻量会话（不解析 traj3d.json）：**账本/状态栏仍叫 `sessions`**，
// 真正发出的 legacy 命令是 `sessions-light`；daemon 侧用 `session.list {lite:true}`。
// 完整点数由三维页按需再取（`loadSessionPoints`），首屏不再为它付 63% 的解析开销。
const SESSIONS_LIGHT_COMMAND = 'sessions-light';
const DAEMON_QUERY_ARGS = { sessions: { lite: true } };

let rustPillChecked = false;
async function refreshRustPill(force = false) {
  const pill = $('#rust-pill');
  if (!pill) return;
  if (rustPillChecked && !force) return;
  if (!window.shell || !window.shell.daemonCall) {
    pill.hidden = true;
    return;
  }
  try {
    const res = await window.shell.daemonCall('system.native_info', {});
    if (res && res.ok && res.data && res.data.rust_core_available === true) {
      rustPillChecked = true;
      pill.textContent = 'Rust Core v2';
      const meta = [
        res.data.rust_core_version ? `v${res.data.rust_core_version}` : '',
        res.data.simd ? `SIMD: ${res.data.simd}` : '',
      ].filter(Boolean).join(' · ');
      pill.title = meta || 'Native Rust acceleration core active';
      pill.hidden = false;
    } else {
      if (res && res.ok) rustPillChecked = true;
      pill.hidden = true;
    }
  } catch {
    pill.hidden = true;
  }
}

async function refreshDaemonPill() {
  const pill = $('#daemon-pill');
  if (!pill) return;
  if (!window.shell || !window.shell.daemonInfo) {
    pill.hidden = true;
    return;
  }
  try {
    const info = await window.shell.daemonInfo();
    if (info && info.running && info.port) {
      pill.textContent = `daemon_v${info.protocol || 1} :${info.port}`;
      pill.title = `PID ${info.pid || '—'} · started ${info.startedAt || '—'}`;
      pill.hidden = false;
      void refreshRustPill(false);
    } else {
      pill.hidden = true;
    }
  } catch {
    pill.hidden = true;
  }
}

async function queryDaemonFirst(command) {
  const rpcMethod = DAEMON_QUERY_MAP[command];
  // sessions 逻辑名对应的 legacy 命令是轻量查询，daemon 侧带上 lite 参数。
  const wire = command === 'sessions' ? SESSIONS_LIGHT_COMMAND : command;
  const rpcArgs = DAEMON_QUERY_ARGS[command] || {};
  if (rpcMethod && window.shell && window.shell.daemonCall) {
    try {
      const res = await window.shell.daemonCall(rpcMethod, rpcArgs);
      if (res && res.ok) {
        void refreshDaemonPill();
        return res;
      }
    } catch {
      // daemon 不可用时优雅回落到 legacy query
    }
  }
  return query(wire);
}

async function loadDiagnostics() {
  $('#dev-guard').textContent = 'checking…';
  $('#dev-standards').textContent = 'checking…';
  const result = await query('diagnostics');
  state.data.diagnostics = result.ok ? result.data : null;
  renderOverview();
}

let refreshGeneration = 0;
// 相机列表是另一条慢查询：新请求让旧响应作废，避免迟到结果改掉当前快照。
let cameraLoadGeneration = 0;
let cancelRefreshWait = null;
// 三维页按需取点数：每次发起递增代次，慢的旧响应按代次丢弃；`trajPointsLoaded`
// 标记当前一轮轻量列表是否已经合并过点数（`loadAll` 刷新成功会复位它）。
let trajPointsGeneration = 0;
let trajPointsLoaded = false;

const QUERY_LABEL_KEYS = {
  sessions: 'querySessions', status: 'queryStatus',
  tasks: 'queryTasks', diagnostics: 'queryDiagnostics',
};
const queryFreshness = {};

function queryTime(at) {
  return new Date(at).toLocaleTimeString(state.lang);
}

// 状态栏只把**这一轮真的成功**的查询算作已连接；缓存数据单独标成
// “上次成功 …”，免得旧数据让断开的桥看起来还活着。
function queryStatusText(names) {
  const total = names.length;
  const fresh = names.filter((name) => queryFreshness[name]?.ok === true).length;
  const parts = [`${fresh}/${total} ${t('queryFresh')}`];
  names.forEach((name) => {
    const entry = queryFreshness[name];
    if (!entry || entry.ok !== false) return;
    const label = t(QUERY_LABEL_KEYS[name]);
    if (entry.timedOut) {
      const stale = entry.lastSuccessAt
        ? ` (${t('queryStale')} ${queryTime(entry.lastSuccessAt)})` : '';
      parts.push(`${label} ${t('queryTimedOut')}${stale}`);
    } else if (entry.lastSuccessAt) {
      parts.push(`${label} ${t('queryStale')} ${queryTime(entry.lastSuccessAt)}`);
    } else {
      parts.push(`${label} ${t('queryFailed')}`);
    }
  });
  return parts.join(' · ');
}
function beginQueryFreshness(names) {
  names.forEach((name) => {
    const previous = queryFreshness[name];
    queryFreshness[name] = {
      ok: null,
      timedOut: false,
      lastSuccessAt: previous ? previous.lastSuccessAt : null,
    };
  });
}

function paintRefreshStatus(names, loading) {
  const fresh = names.filter((name) => queryFreshness[name]?.ok === true).length;
  const summary = queryStatusText(names);
  if (loading) {
    setConnection(state.connected, `${t('connecting')} · ${summary}`);
    return;
  }
  const ok = fresh > 0;
  setConnection(ok, `${t(ok ? 'connected' : 'notConnected')} · ${summary}`);
}

// 只在焦点确实在这个分区里时跳过重绘；别的页面正在输入不影响这里。
function formFocusWithin(selector) {
  const active = document.activeElement;
  if (!active || typeof active.matches !== 'function'
      || !active.matches('input, select, textarea')) return false;
  const root = $(selector);
  if (!root) return false;
  return root === active || (typeof root.contains === 'function' && root.contains(active));
}

async function loadAll(quiet = false, withDiagnostics = true) {
  const generation = ++refreshGeneration;
  // 新一轮开始时先放掉上一轮：它立刻从 await 里醒来并按代次退出，
  // 10 秒计时器也一起清掉，不会留在后台继续占着。
  if (cancelRefreshWait) {
    const cancel = cancelRefreshWait;
    cancelRefreshWait = null;
    cancel();
  }
  const names = withDiagnostics
    ? ['sessions', 'status', 'tasks', 'diagnostics']
    : ['sessions', 'status', 'tasks'];
  beginQueryFreshness(names);
  const pending = new Set(names);
  let successes = 0;
  state.loading = true;
  paintRefreshStatus(names, true);

  const update = (name, result) => {
    if (generation !== refreshGeneration || !pending.delete(name)) return;
    const entry = queryFreshness[name];
    if (result && result.ok) {
      state.data[name] = result.data;
      entry.ok = true;
      entry.lastSuccessAt = Date.now();
      successes += 1;
      if (name === 'sessions') {
        // 轻量刷新到位：之前发出的完整点数响应一律作废，进入三维页时重新取。
        // 这一步也是「新刷新让旧完整响应作废」的开关。
        trajPointsGeneration += 1;
        trajPointsLoaded = false;
        // 用户正停在三维页：新轻量列表已没有点数，立即重绘下拉（点数显示「· 3D」），
        // 并异步再取一轮完整点数。代次守卫保证在途的旧完整响应不会覆盖这一轮，
        // 也不会改用户已选的会话（合并只写点数）。
        if (state.nav === 'viewer3d') {
          renderViewer();
          void loadSessionPoints();
        }
      }
      renderOverview();
      // 用户正在这个分区里输入时不要重绘：innerHTML 会把焦点和框里的文字一起换掉。
      if (name === 'sessions' && state.nav === 'data'
          && !formFocusWithin('.stage[data-stage="data"]')) renderData();
    } else {
      entry.ok = false;
      entry.timedOut = !!(result && result.timedOut);
    }
    paintRefreshStatus(names, pending.size > 0);
  };
  let timer = null;
  let cancelWait = null;
  const cancelled = new Promise((resolve) => { cancelWait = resolve; });
  const abort = () => {
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
    cancelWait('cancelled');
  };
  cancelRefreshWait = abort;
  const timedOut = new Promise((resolve) => {
    timer = setTimeout(() => {
      timer = null;
      resolve('timeout');
    }, 10000);
  });
  const queries = names.map(async (name) => {
    try {
      update(name, await queryDaemonFirst(name));
    } catch {
      update(name, { ok: false });
    }
  });
  await Promise.race([Promise.all(queries), timedOut, cancelled]);
  if (timer !== null) {
    clearTimeout(timer);
    timer = null;
  }
  if (generation !== refreshGeneration) return;
  if (cancelRefreshWait === abort) cancelRefreshWait = null;
  for (const name of [...pending]) update(name, { ok: false, timedOut: true });
  state.loading = false;
  paintRefreshStatus(names, false);
  void refreshDaemonPill();
  if (!quiet) toast(successes > 0 ? t('toastRefreshed') : t('toastBridgeFail'));
}
async function loadCameras(quiet = true) {
  const generation = ++cameraLoadGeneration;
  const result = await call('cameras');
  if (generation !== cameraLoadGeneration) return;
  state.cameras = result.ok ? result.data : null;
  if (!quiet && !result.ok) toast(result.error);
  renderCameras();
  syncCamerasModule();
}

// ---------------- 相机预览（真画面） ----------------
// 二进制 JPEG 通过主进程的 preview:event 到达渲染层。
// 渲染层只保留每一路的最新帧 URL，页面重绘时可复用 <img> 的图像，
// 不会因为一次刷新就黑屏。
function previewFrame(slot) {
  return state.preview.frames[slot] || '';
}

function setPreviewFrame(slot, next = '') {
  const previous = previewFrame(slot);
  state.preview.frames[slot] = next;
  if (previous && previous !== next) URL.revokeObjectURL(previous);
}

function previewRunning(slot) {
  return !!(state.preview.active[slot] && state.preview.active[slot].running);
}

function previewActive(slot) {
  return !!state.preview.active[slot];
}

function previewTag(slot) {
  if (state.preview.status[slot] === 'error') return t('prevErrTitle');
  if (previewRunning(slot)) return t('prevLive');
  if (state.preview.info[slot]) return t('prevIdle');
  return '—';
}

// 预览失败的**常驻**错误条（不自动消失）。
// 为什么不能只 toast：toast 2.8 秒后就没了，而"打不开相机"是用户必须照着
// 做点什么的失败 —— 上一版就是 toast 一闪 + 空状态只剩"选一台相机"，
// 用户原话"点了没反应"。这里保留全文（多行原因）+ 下一步，直到重试或换设备。
const PREVIEW_ACCESS_DENIED = /\b0x80070005\b/i;

function previewError(slot) {
  const text = state.preview.errors[slot];
  if (!text) return null;
  const lines = String(text).split('\n').map((line) => line.trim()).filter(Boolean);
  const reason = lines.filter((line) => !/^下一步[:：]/.test(line)).join('\n');
  const next = lines.find((line) => /^下一步[:：]/.test(line)) || '';
  return {
    reason: reason || String(text),
    next: PREVIEW_ACCESS_DENIED.test(reason) ? t('prevAccessDenied') : next.replace(/^下一步[:：]\s*/, ''),
  };
}

function clearPreviewError(slot) {
  if (!state.preview.errors[slot]) return;
  delete state.preview.errors[slot];
  if (state.preview.status[slot] === 'error') state.preview.status[slot] = '';
}

function previewErrorHtml(slot) {
  const err = previewError(slot);
  if (!err) return '';
  return `<div class="cam-error" data-preview-error="${slot}" role="alert">
      <svg><use href="#i-warn"/></svg>
      <div>
        <strong>${esc(t('prevErrTitle'))}</strong>
        <pre>${esc(err.reason)}</pre>
        ${err.next ? `<small>${esc(t('prevErrHint'))}：${esc(err.next)}</small>` : ''}
      </div>
      <button class="btn small" data-preview-dismiss="${slot}">${esc(t('prevErrDismiss'))}</button>
    </div>`;
}

function paintPreview(slot) {
  const frame = previewFrame(slot);
  $$(`img[data-preview-slot="${slot}"]`).forEach((img) => {
    if (frame) {
      if (img.getAttribute('src') !== frame) img.setAttribute('src', frame);
      img.classList.add('on');
    } else {
      img.removeAttribute('src');
      img.classList.remove('on');
    }
  });
  $$(`[data-preview-empty="${slot}"]`).forEach((node) => {
    node.classList.toggle('hide', !!frame || !!previewError(slot));
  });
}

function applyPreviewEvent(message) {
  if (!message || !message.type) return;
  const slot = message.slot || 'main';
  if (message.type === 'ready') {
    state.preview.status[slot] = 'live';
    state.preview.info[slot] = `${message.width}×${message.height}`;
    // 真出帧了：上一条错误已经作废，清掉（否则错误条会一直挂着）。
    clearPreviewError(slot);
    if (state.preview.active[slot]) state.preview.active[slot].running = true;
    paintPreview(slot);
    renderStages();
  } else if (message.type === 'frame') {
    const jpeg = message.jpegBytes;
    if (!ArrayBuffer.isView(jpeg) || !jpeg.byteLength) return;
    setPreviewFrame(slot, URL.createObjectURL(new Blob([jpeg], { type: 'image/jpeg' })));
    paintPreview(slot);
  } else if (message.type === 'error') {
    state.preview.status[slot] = 'error';
    // 失败原因是多行的（后端/分辨率逐条列），toast 只放第一行；全文进 state。
    state.preview.errors[slot] = String(message.error || 'error');
    if (state.preview.active[slot]) state.preview.active[slot].running = false;
    toast(`${t('prevFail')} ${state.preview.errors[slot].split('\n')[0].slice(0, 160)}`);
    paintPreview(slot);
    renderStages();
  } else if (message.type === 'exit') {
    const wasRunning = previewRunning(slot);
    const hadError = state.preview.status[slot] === 'error';
    state.preview.status[slot] = hadError ? 'error' : '';
    state.preview.active[slot] = null;
    setPreviewFrame(slot);
    if (!wasRunning && !hadError) {
      // 从没 ready 过就退出 = 打不开。上一版这里**静默**（只在 wasRunning 时 toast），
      // 于是"相机打不开"在界面上完全看不出原因。现在落成常驻错误条。
      const tail = (message.tail || []).join(' ').slice(0, 300);
      state.preview.status[slot] = 'error';
      state.preview.errors[slot] = [
        `预览进程在打开相机前就退出了（退出码 ${message.code ?? '?'}）。`,
        tail ? `原始输出：${tail}` : '',
        `下一步：先点「开始预览」重试一次；仍然如此就跑 `
          + `python apps/tools/cameras.py identify 确认这台相机能出图。`,
      ].filter(Boolean).join('\n');
      toast(`${t('prevFail')} ${t('prevErrTitle')}`);
    } else if (hadError) {
      const denialCode = (message.tail || []).join(' ').match(PREVIEW_ACCESS_DENIED);
      if (denialCode && !PREVIEW_ACCESS_DENIED.test(state.preview.errors[slot])) {
        state.preview.errors[slot] += `\nHRESULT ${denialCode[0]}`;
      }
    } else if (wasRunning) {
      const tail = (message.tail || []).join(' ').slice(0, 180);
      if (message.code) toast(`${t('prevStopped')} (${message.code}) ${tail}`);
    }
    paintPreview(slot);
    renderStages();
  }
}

async function startPreview(slot, device, role = '') {
  if (!window.shell || !window.shell.previewStart) {
    toast(t('toastNoShell'));
    return;
  }
  const identity = device?.identity || '';
  const active = state.preview.active[slot];
  if (active && active.identity === identity && active.role === role) return;
  // 换设备/重试就清掉旧错误：错误条只描述**这一次**尝试。
  clearPreviewError(slot);
  const request = {
    running: false, index: device ? device.order : 0, role,
    identity, name: device ? device.name : '',
  };
  state.preview.active[slot] = request;
  setPreviewFrame(slot);
  state.preview.info[slot] = '';
  state.preview.status[slot] = 'opening';
  renderStages();
  const result = await window.shell.previewStart({
    slot,
    // 只传身份 / 角色：主进程与 Python 侧都不许拿 PnP 位次当采集索引。
    role,
    identity,
    pnpIndex: device ? device.order : undefined,
    outWidth: 800, fps: 12, quality: 70,
  });
  if (state.preview.active[slot] !== request) return;
  if (!result || !result.ok) {
    state.preview.active[slot] = null;
    state.preview.status[slot] = 'error';
    state.preview.errors[slot] = [
      String((result && result.error) || t('prevFail')),
      `下一步：确认 config/python_env.txt 登记的 Python 可用，再点「开始预览」重试。`,
    ].join('\n');
    paintPreview(slot);
    renderStages();
    toast((result && result.error) || t('prevFail'));
  }
}

async function stopPreview(slot) {
  const request = state.preview.active[slot];
  if (window.shell && window.shell.previewStop) {
    await window.shell.previewStop({ slot });
  }
  if (state.preview.active[slot] !== request) return;
  state.preview.active[slot] = null;
  setPreviewFrame(slot);
  state.preview.info[slot] = '';
  state.preview.status[slot] = '';
  clearPreviewError(slot);
  paintPreview(slot);
  renderStages();
}

async function snapshotPreview(slot, device) {
  if (!window.shell || !window.shell.previewSnapshot) {
    toast(t('toastNoShell'));
    return;
  }
  const result = await window.shell.previewSnapshot({
    role: state.preview.active[slot] ? state.preview.active[slot].role || '' : '',
    identity: device ? device.identity : '',
    pnpIndex: device ? device.order : undefined,
    outWidth: 1280, quality: 85,
  });
  if (result && result.ok) {
    clearPreviewError('cameras');
    toast(`${t('prevSnapped')} ${result.path} (${result.width}×${result.height})`);
  } else {
    state.preview.status['cameras'] = 'error';
    state.preview.errors['cameras'] = [
      String((result && result.error) || t('prevFail')),
      `下一步：抓拍和预览走同一条采集链路 —— 先确认预览能出画面，再抓拍。`,
    ].join('\n');
    paintPreview('cameras');
    renderStages();
    toast(`${t('prevFail')} ${(result && result.error) || ''}`);
  }
}

// 预览通道：一个 slot 一个进程，互不影响。渲染层只订阅一次。
function attachPreviewEvents() {
  if (!window.shell || !window.shell.onPreviewEvent) return;
  window.shell.onPreviewEvent((message) => applyPreviewEvent(message));
}

async function loadPairs() {
  const result = await call('calib-pairs');
  state.pairs = result.ok ? result.data : null;
  const items = state.pairs && state.pairs.items ? state.pairs.items : [];
  if (items.length && !items.some((item) => item.rel === state.calib.pair)) {
    state.calib.pair = items[0].rel;
  }
  renderCalibration();
  // 首屏导航可能早于图像对枚举（相机/图片扫描 ~3s）；默认 pair 定了就重跑
  // 一次预检，否则会停在「session is required」这种假红上。
  if (state.booted && state.calib.pair) {
    void refreshChecks('calibrate-stereo', calibParams());
  }
}

// 轻量首屏只带 id / kind / group / has_traj3d，没有点数。进入三维页再异步取一次
// 完整 `sessions`，把 `traj_points` / `has_traj3d` 按 rel 合并进**已有** items ——
// 不重建、不重排，也绝不改用户已经选中的会话（`state.trajSession`）。
async function loadSessionPoints() {
  if (trajPointsLoaded) return;
  const generation = ++trajPointsGeneration;
  const result = await query('sessions');
  // 代次不符（期间刷新过 / 又发起了新一轮）→ 丢弃这条慢响应，不覆盖新状态。
  if (generation !== trajPointsGeneration) return;
  if (!result || !result.ok || !result.data || !Array.isArray(result.data.items)) {
    // 失败保留轻量列表与选择，仅不合并点数 —— 可重试（下次进入/刷新即可）。
    return;
  }
  mergeSessionPoints(result.data.items);
  trajPointsLoaded = true;
  if (state.nav === 'viewer3d') renderViewer();
}

function mergeSessionPoints(fullItems) {
  const light = state.data.sessions;
  if (!light || !Array.isArray(light.items)) return;
  const byRel = new Map();
  for (const item of fullItems) {
    if (item && item.rel != null) byRel.set(item.rel, item);
  }
  // 只写点数相关字段；列表顺序、group / kind、用户选择都不动。
  for (const item of light.items) {
    const full = byRel.get(item.rel);
    if (!full) continue;
    if (typeof full.traj_points === 'number') item.traj_points = full.traj_points;
    if (full.has_traj3d !== undefined) item.has_traj3d = full.has_traj3d;
  }
}

async function loadTrajectory(session) {
  if (!session) return null;
  state.trajSession = session;
  if (window.Views && window.Views.viewer3d) {
    const data = await window.Views.viewer3d.loadSession(session);
    state.traj = data;
    return state.traj;
  }
  const result = await call('trajectory', { session });
  state.traj = result.ok ? result.data : null;
  renderViewer();
  requestAnimationFrame(drawCloud);
  return state.traj;
}

// ---------- 渲染 ----------
function sparkline(items) {
  const values = items.slice(0, 14).map((s) => Number(s.frames) || 0).reverse();
  if (!values.length) return `<div class="empty-line">${esc(t('noSessions'))}</div>`;
  const max = Math.max(...values, 1);
  const pts = values.map((v, i) =>
    `${(i / Math.max(values.length - 1, 1)) * 420},${58 - (v / max) * 48}`).join(' ');
  return `<svg class="sparkline" viewBox="0 0 420 64" preserveAspectRatio="none">
    <polyline points="${pts}" fill="none" stroke="var(--accent)" stroke-width="2"/>
    ${values.map((v, i) => `<circle cx="${(i / Math.max(values.length - 1, 1)) * 420}" cy="${58 - (v / max) * 48}" r="2.5" fill="var(--accent-2)"/>`).join('')}
  </svg><div class="spark-caption">${esc(t('sessionTrend'))} · max ${max} ${esc(t('frames'))}</div>`;
}

// S10-A：总览 4 步快速上手就绪条。卡片可点直达对应工作台；
// 就绪状态只用 CSS 类（.badge-ok / .badge-warn）表达，绝不写内联样式。
function renderQuickStartStrip() {
  const page = $('.page[data-page="overview"]');
  if (!page) return;
  let strip = $('#overview-qs-strip');
  if (!strip) {
    strip = document.createElement('div');
    strip.id = 'overview-qs-strip';
    strip.className = 'qs-strip';
    const head = page.querySelector('.page-head');
    if (head) head.insertAdjacentElement('afterend', strip);
    else page.appendChild(strip);
  }
  const status = state.data.status;
  const roles = Array.isArray(status?.camera_roles) ? status.camera_roles : [];
  const bound = roles.filter((name) => ['left', 'right', 'main'].includes(name));
  const cal = status && status.calibration ? status.calibration : {};
  const stereoReady = !!(cal.stereo && cal.stereo.present);
  const monoReady = !!(cal.mono && cal.mono.present);
  const sessions = state.data.sessions;
  const count = sessions && typeof sessions.total === 'number' ? sessions.total : 0;
  const steps = [
    {
      num: '①', key: 'camera', label: '相机绑定', ready: bound.length > 0,
      meta: bound.length ? bound.join(' · ') : '未绑定角色', nav: 'cameras',
    },
    {
      num: '②', key: 'calib', label: '标定质量', ready: stereoReady || monoReady,
      meta: stereoReady ? '双目标定已就绪' : (monoReady ? '单目标定已就绪' : '尚无标定文件'),
      nav: stereoReady ? 'stereo' : (monoReady ? 'mono' : 'stereo'),
    },
    {
      num: '③', key: 'data', label: '录制与数据', ready: count > 0,
      meta: count > 0 ? `${count} 个会话` : '尚无会话', nav: 'data',
    },
    {
      num: '④', key: 'help', label: '三维与帮助', ready: true,
      meta: '3D 轨迹 · 操作指南', nav: 'viewer3d',
    },
  ];
  strip.innerHTML = steps.map((step) =>
    `<button type="button" class="qs-step ${step.ready ? 'is-ready' : ''}" ` +
      `data-qs-nav="${step.key}" data-qs-view="${step.nav}">` +
      `<span class="qs-step-num">${esc(step.num)}</span>` +
      `<span class="qs-step-label">${esc(step.label)}</span>` +
      `<span class="qs-step-meta ${step.ready ? 'badge-ok' : 'badge-warn'}">${esc(step.meta)}</span>` +
      `<span class="qs-kbd">${step.key === 'help' ? 'Ctrl+/' : '→'}</span>` +
    `</button>`).join('');
}

function renderOverview() {
  renderQuickStartStrip();
  const sessions = state.data.sessions;
  const status = state.data.status;
  const tasks = state.data.tasks;
  const diag = state.data.diagnostics;
  const sessionItems = sessions && Array.isArray(sessions.items) ? sessions.items : [];
  const taskItems = tasks && Array.isArray(tasks.items) ? tasks.items : [];

  $('#sessions-value').textContent = sessions ? String(sessions.total) : '—';
  $('#sessions-foot').textContent = sessions
    ? `${t('sessionsFound')} · ${t('liveData')}` : t('notConnected');

  const roles = Array.isArray(status?.camera_roles) ? status.camera_roles : null;
  const bindingLabel = roles ? (roles.join(' · ') || t('unbound')) : t('notConnected');

  const stereoFile = status?.calibration?.stereo?.present;

  $('#python-value').textContent = status?.python ?? '—';
  const versions = status?.versions;
  $('#python-foot').textContent = versions
    ? [versions.cv2, versions.numpy].filter(Boolean).join(' · ') || '—' : t('notConnected');

  const cameraReadiness = $('#readiness-camera');
  const calibReadiness = $('#readiness-calib');
  if (cameraReadiness) {
    cameraReadiness.textContent = bindingLabel;
  }
  if (calibReadiness) {
    calibReadiness.textContent = typeof stereoFile === 'boolean' ? t(stereoFile ? 'present' : 'missing') : '—';
  }

  const rows = $('#task-rows');
  if (!rows) return;
  rows.innerHTML = `<div class="task-row head"><span>${esc(t('taskName'))}</span><span>${esc(t('taskState'))}</span><span>${esc(t('taskProgress'))}</span><span>${esc(t('taskTime'))}</span></div>`;
  $('#task-count').textContent = tasks?.total ?? '—';
  if (!taskItems.length) {
    const message = Array.isArray(tasks?.items) ? `0 · ${t('fromRegistry')}` : t('notConnected');
    rows.insertAdjacentHTML('beforeend', `<div class="empty-line">${esc(message)}</div>`);
  }
  taskItems.slice(0, 4).forEach((item) => {
    const stateKey = { done: 'stateDone', failed: 'stateFailed', running: 'stateRunning', unknown: 'stateUnknown' }[item.state] || 'stateUnknown';
    rows.insertAdjacentHTML('beforeend',
      `<div class="task-row"><span><i class="dot ${esc(item.state)}"></i>${esc(item.title)}</span>` +
      `<span class="pill ${esc(item.state)}">${esc(t(stateKey))}</span>` +
      `<span class="mono">${item.elapsed_s == null ? '—' : `${item.elapsed_s}s`}</span>` +
      `<span class="mono">${esc(item.owner || '—')}</span></div>`);
  });

  const list = $('#session-items');
  if (!list) return;
  list.innerHTML = '';
  if (!sessionItems.length) list.innerHTML = `<div class="empty-line">${esc(t('noSessions'))}</div>`;
  sessionItems.slice(0, 3).forEach((item) => {
    list.insertAdjacentHTML('beforeend',
      `<div class="session-item"><span class="session-icon"><svg><use href="#i-folder"/></svg></span>` +
      `<div><strong class="mono">${esc(item.id)}</strong><small>${esc(item.group)} · ${item.frames} ${esc(t('frames'))}</small></div>` +
      `<span class="session-state">${esc(item.created || '—')}</span></div>`);
  });

  if (diag) {
    $('#dev-guard').textContent = diag.i18n
      ? (diag.i18n.ok ? `0 ${t('findings')}` : `${diag.i18n.findings || '?'} ${t('findings')}`) : '—';
    $('#dev-standards').textContent = diag.standards
      ? (diag.standards.ok ? 'PASS' : 'FAIL') : '—';
    $('#dev-bridge').textContent = state.connected ? 'OK' : t('checkFailed');
    $('#dev-guard').className = diag.i18n && diag.i18n.ok ? 'ok' : '';
    $('#dev-standards').className = diag.standards && diag.standards.ok ? 'ok' : '';
  }
}

function statusRows() {
  const s = state.data.status;
  if (!s) return `<div class="empty-line">${esc(t('notConnected'))}</div>`;
  const rows = [
    [t('runtime'), `${s.python} · ${s.platform}`],
    ['cv2 / numpy', `${s.versions.cv2} / ${s.versions.numpy}`],
    [t('healthCapture'), s.camera_roles.length ? s.camera_roles.join(', ') : t('unbound')],
    [t('healthStereo'), s.calibration.stereo.present ? t('present') : t('missing')],
  ];
  return rows.map(([k, v]) => `<div class="kv-row"><span>${esc(k)}</span><b class="mono">${esc(v)}</b></div>`).join('');
}

function sessionTable(filter = '') {
  const data = state.data.sessions;
  const items = data && Array.isArray(data.items) ? data.items : [];
  const q = filter.trim().toLowerCase();
  const hits = q ? items.filter((s) =>
    `${s.id} ${s.group} ${s.schema}`.toLowerCase().includes(q)) : items;
  if (!hits.length) return `<div class="empty-line">${esc(t('noSessions'))}</div>`;
  return `<div class="data-table"><div class="data-row head"><span>ID</span><span>${esc(t('group'))}</span><span>${esc(t('frames'))}</span><span>${esc(t('created'))}</span></div>` +
    hits.slice(0, 40).map((s) =>
      `<div class="data-row" data-session="${esc(s.rel)}"><span class="mono">${esc(s.id)}${s.has_traj3d ? ' · 3D' : ''}</span><span>${esc(s.group)}</span><span>${s.frames || '—'}</span><span>${esc(s.created || '—')}</span></div>`).join('') +
    `</div>`;
}

function groupCards() {
  const data = state.data.sessions;
  const items = data && Array.isArray(data.items) ? data.items : [];
  const groups = new Map();
  items.forEach((s) => groups.set(s.group, (groups.get(s.group) || 0) + 1));
  if (!groups.size) return `<div class="empty-line">${esc(t('noSessions'))}</div>`;
  return `<div class="quick-grid">` + Array.from(groups.entries()).map(([name, count]) =>
    `<div class="quick-card static"><span class="quick-icon blue"><svg><use href="#i-folder"/></svg></span><strong>${esc(name)}</strong><span>${count} ${esc(t('sessionsFound'))}</span></div>`).join('') + `</div>`;
}

function checkList(action) {
  const report = state.preflight[action];
  if (!report) return `<div class="empty-line">${esc(t('recPreflight'))}…</div>`;
  return report.checks.map((check) => `<div class="check-row ${check.ok ? 'ok' : 'bad'}">
    <svg><use href="#${check.ok ? 'i-check' : 'i-warn'}"/></svg>
    <div><strong>${esc(check.id)}</strong><span>${esc(check.detail)}</span>
    ${check.ok || !check.hint ? '' : `<small>${esc(t(check.hint))}</small>`}</div>
    </div>`).join('');
}

/**
 * 按预览下拉当前选中的值，找出对应的相机对象（PnP 或 GenTL）。
 *
 * ## 为什么需要它（2026-11-29 全流程审计）
 *
 * 预览下拉本来只列 PnP 设备，所以调用点直接搜 `state.cameras.devices`。
 * 加上工业相机后，GenTL 项也进了下拉，但搜索仍只在 PnP 列表里 ——
 * 选中工业相机后点「开始预览」/「抓拍」会 **`device === undefined` → 静默 return**，
 * 界面上什么都不发生，也没有 toast。用户只会觉得"按钮坏了"。
 *
 * 这里把两路并起来按 identity 找：PnP 的 identity 是 InstanceId，
 * GenTL 的是 `gentl:<serial>`，两种都能命中。
 */
function findCameraForPreview() {
  const select = $('#prev-device');
  const identity = select ? select.value : '';
  if (!identity) return null;
  const data = state.cameras || {};
  const pnp = (data.devices || []).find((item) => item.identity === identity);
  if (pnp) return pnp;
  const gentl = ((data.gentl && data.gentl.devices) || [])
    .find((item) => `gentl:${item.serial}` === identity);
  if (!gentl) return null;
  // 造一个与 PnP 设备同形的对象：order 留空（GenTL 没有编号，不许伪造 0），
  // identity 用 gentl:<serial>（preview_host 认这个前缀）。
  return {
    order: undefined,
    identity: `gentl:${gentl.serial}`,
    name: gentl.model || gentl.display_name || gentl.serial || 'GenTL',
  };
}

// S4-A：可见相机页由 window.Views.cameras 独占渲染。这里只把权威数据快照
// （python:call cameras 的 state.cameras）推给它，预览错误条 / 空状态 / 绑定
// 按钮等选择器全部由模块按同一份 DOM 契约生成，不再有第二份 innerHTML。
function renderCameras() {
  if (window.Views && window.Views.cameras) {
    window.Views.cameras.render(state.cameras);
  }
}

function renderCapture() {
  const stage = $('.stage[data-stage="capture"]');
  if (!stage) return;
  const task = state.task && state.task.page === 'capture' ? state.task : null;
  const report = state.preflight['record-stereo'];
  const blocked = !!report && report.ok === false;
  // 单目：后端（apps/tools/app_command.py:312 `record-mono`）早就实现了，
  // 渲染层却一个入口都没有 —— 用户原话"完全没有可以执行的功能"。
  // 这里和双目共用同一套 UX：预检 → 开始 → 轮询日志 → 停止。
  //
  // 2026-12-02 用户反馈「单目/双目等选择没有那么明晰方便」：上一版把双目、
  // 单目、会话三块**并列**铺在同一页，参数各占一张卡，看不出"我现在到底要录
  // 哪一路"。现在改成**先选一路，只渲染那一路的参数**（与 Tk 的两个独立模式窗
  // 同一语义：模式 = 你进的是哪个窗口，不是页面上的一个下拉框）。
  // 会话列表两路共用，留在下面。
  const capMode = state.captureMode === 'mono' ? 'mono' : 'stereo';
  const modePick = `<div class="panel">
      <div class="panel-head"><div><h2>${esc(t('capModeTitle'))}</h2><p>${esc(t('capModeHint'))}</p></div></div>
      <div class="mode-pick">
        <button class="mode-card ${capMode === 'stereo' ? 'on' : ''}" data-cap-mode="stereo" ${task && task.running ? 'disabled' : ''}>
          <svg><use href="#i-camera"/></svg>
          <strong>${esc(t('capModeStereoS'))}</strong>
          <span>${esc(t('capModeStereoSub'))}</span>
        </button>
        <button class="mode-card ${capMode === 'mono' ? 'on' : ''}" data-cap-mode="mono" ${task && task.running ? 'disabled' : ''}>
          <svg><use href="#i-record"/></svg>
          <strong>${esc(t('capModeMonoS'))}</strong>
          <span>${esc(t('capModeMonoSub'))}</span>
        </button>
      </div>
    </div>`;
  // 单目/双目各自的预检报告与任务。`monoReport` 必须在这里定义 ——
  // 上面那段只算 `blocked`，别把它当成已经取过。
  const monoReport = state.preflight['record-mono'];
  const monoBlocked = !!monoReport && monoReport.ok === false;
  const monoTask = task && task.action === 'record-mono' ? task : null;
  const devices = (state.cameras && Array.isArray(state.cameras.devices))
    ? state.cameras.devices : [];
  const bound = (state.cameras && state.cameras.bound) || {};
  const roles = Array.from(new Set(['main', ...Object.keys(bound)]));
  // 角色显示：GenTL 角色没有 identity（身份是 serial），只写 name||identity
  // 会让工业相机在单目下拉里显示成一串空白（2026-12-02）。
  const roleLabel = (role) => {
    const info = bound[role];
    if (!info) return `${role} · ${t('monoNoMain')}`;
    const leaf = info.serial || info.name || info.identity || '';
    return leaf ? `${role} · ${leaf}` : role;
  };
  const roleOptions = roles.map((role) => `<option value="${esc(role)}" ${state.mono.camera === role ? 'selected' : ''}>${esc(roleLabel(role))}</option>`).join('');
  const devOptions = [`<option value="">${esc(t('monoDirect'))}</option>`]
    .concat(devices.map((device) => `<option value="id:${esc(device.identity)}" ${state.mono.device === `id:${device.identity}` ? 'selected' : ''}>#${device.order} ${esc(device.name || '')}</option>`))
    .join('');
  const recordFields = `
    <label>${esc(t('recDuration'))}<input id="rec-duration" value="${esc(state.record.duration)}"></label>
    <label>${esc(t('recFps'))}<input id="rec-fps" value="${esc(state.record.fps)}" placeholder="${esc(t('recOptional'))}"></label>
    <label>${esc(t('recWidth'))}<input id="rec-width" value="${esc(state.record.width)}"></label>
    <label>${esc(t('recHeight'))}<input id="rec-height" value="${esc(state.record.height)}"></label>`;
  const stereoPanel = `<div class="panel">
      <div class="panel-head"><div><h2>${esc(t('recParams'))}</h2><p>${esc(t('recHeadless'))}</p></div><span class="panel-tag">STEREO</span></div>
      <div class="form-grid">
        <label>${esc(t('recLabel'))}<input id="rec-label" value="${esc(state.record.label)}" placeholder="ball-a"></label>
        ${recordFields}
      </div>
      <div class="check-head"><h3>${esc(t('recPreflight'))}</h3><button class="btn small" id="record-check">${esc(t('retry'))}</button></div>
      <div class="checks" id="checks-record-stereo">${checkList('record-stereo')}</div>
      <div class="task-bar">
        <button class="btn primary" id="record-start" ${task && task.running || blocked ? 'disabled' : ''}><svg><use href="#i-play"/></svg><span>${esc(t('recStart'))}</span></button>
        <button class="btn danger" id="record-stop" ${task && task.running ? '' : 'disabled'}><svg><use href="#i-stop"/></svg><span>${esc(t('recStop'))}</span></button>
        <span class="task-state" id="record-state">${task ? esc(taskLine(task)) : esc(t('notStarted'))}</span>
      </div>
      <div class="log-head"><h3>${esc(t('recLog'))}</h3><span class="mono" id="record-log-path">${task ? esc(task.log || '') : ''}</span></div>
      <pre class="log-box" id="record-log">${task && task.lines.length ? esc(task.lines.join('\n')) : esc(t('recNoLog'))}</pre>
    </div>`;
  const monoPanel = `<div class="panel">
      <div class="panel-head"><div><h2>${esc(t('monoTitle'))}</h2><p>${esc(t('monoSub'))}</p></div><span class="panel-tag">MONO</span></div>
      <div class="form-grid tight">
        <label>${esc(t('monoCamera'))}<select id="mono-role">${roleOptions}</select></label>
        <label>${esc(t('monoDirect'))}<select id="mono-device">${devOptions}</select></label>
        ${recordFields}
      </div>
      <div class="check-head"><h3>${esc(t('monoCheck'))}</h3><button class="btn small" id="mono-check">${esc(t('retry'))}</button></div>
      <div class="checks" id="checks-record-mono">${checkList('record-mono')}</div>
      <div class="task-bar">
        <button class="btn primary" id="mono-start" ${task && task.running || monoBlocked ? 'disabled' : ''}><svg><use href="#i-record"/></svg><span>${esc(t('monoStart'))}</span></button>
        <button class="btn danger" id="mono-stop" ${monoTask && monoTask.running ? '' : 'disabled'}><svg><use href="#i-stop"/></svg><span>${esc(t('recStop'))}</span></button>
        <span class="task-state" id="mono-state">${monoTask ? esc(taskLine(monoTask)) : esc(t('notStarted'))}</span>
      </div>
      <div class="cam-note">${esc(t('monoHeadless'))}</div>
      <div class="log-head"><h3>${esc(t('recLog'))}</h3><span class="mono">${monoTask ? esc(monoTask.log || '') : ''}</span></div>
      <pre class="log-box short" id="mono-log">${monoTask && monoTask.lines.length ? esc(monoTask.lines.join('\n')) : esc(t('recNoLog'))}</pre>
    </div>`;
  stage.innerHTML = `${modePick}
    ${capMode === 'mono' ? monoPanel : stereoPanel}
    <div class="panel">
      <div class="panel-head"><div><h2>${esc(t('stageSessions'))}</h2><p>${esc(t('recentSessionsSub'))}</p></div><span class="panel-tag">${state.data.sessions ? state.data.sessions.total : 0}</span></div>
      <label class="side-search stage-search"><svg><use href="#i-search"/></svg><input id="stage-filter-capture" type="search" placeholder="${esc(t('filterNav'))}"></label>
      ${sessionTable()}
    </div>`;
}

function renderCalibration() {
  const stage = $('.stage[data-stage="calibration"]');
  if (!stage) return;
  const task = state.task && state.task.page === 'calibration' ? state.task : null;
  const report = state.preflight['calibrate-stereo'];
  const blocked = !!report && report.ok === false;
  const pairs = state.pairs && Array.isArray(state.pairs.items) ? state.pairs.items : [];
  const pairRows = pairs.length ? pairs.map((item) => `<button class="pair-row ${state.calib.pair === item.rel ? 'active' : ''}" data-pair="${esc(item.rel)}">
      <span class="mono">${esc(item.id)}</span><span>${item.pairs} ${esc(t('calPairCount'))}</span>
    </button>`).join('') : `<div class="empty-line">${esc(t('calNoPairs'))}</div>`;
  stage.innerHTML = `<div class="panel">
      <div class="panel-head"><div><h2>${esc(t('calPairs'))}</h2><p>${esc(t('calOffline'))}</p></div><span class="panel-tag">${pairs.length}</span></div>
      <div class="pair-list">${pairRows}</div>
      <div class="form-grid tight">
        <label>${esc(t('calCols'))}<input id="cal-cols" value="${esc(state.calib.cols)}"></label>
        <label>${esc(t('calRows'))}<input id="cal-rows" value="${esc(state.calib.rows)}"></label>
        <label>${esc(t('calSquare'))}<input id="cal-square" value="${esc(state.calib.square)}"></label>
      </div>
      <label class="switch-row"><input type="checkbox" id="cal-force" ${state.calib.force ? 'checked' : ''}><span>${esc(t('calForce'))}</span></label>
      <!-- 2026-11-29：拍标定板图。以前 Electron 只能做**离线**标定（选图像对 →
           开始），而"图从哪来"这一步没有入口 —— 从 Electron 走标准流程第一步
           就断了，必须回 Tk 或命令行。现在补上：选一段 → 拍。 -->
      <div class="check-head"><h3>${esc(t('capBoardTitle'))}</h3></div>
      <div class="form-grid tight">
        <label>${esc(t('capBoardStage'))}<select id="cap-stage">
          ${['left', 'right', 'ref', 'dual_b', 'ref_pair'].map((s) =>
            `<option value="${s}" ${state.calib.stage === s ? 'selected' : ''}>${esc(t('capStage_' + s))}</option>`).join('')}
        </select></label>
        <label>${esc(t('capBoardTarget'))}<input id="cap-target" value="${esc(state.calib.capTarget || '20')}"></label>
      </div>
      <div class="task-bar">
        <button class="btn" id="cap-check">${esc(t('recPreflight'))}</button>
        <button class="btn primary" id="cap-start" ${task && task.running ? 'disabled' : ''}><svg><use href="#i-camera"/></svg><span>${esc(t('capBoardStart'))}</span></button>
      </div>
      <div class="checks" id="checks-capture-board">${checkList('capture-board')}</div>
      <div class="check-head"><h3>${esc(t('recPreflight'))}</h3><button class="btn small" id="cal-check">${esc(t('retry'))}</button></div>
      <div class="checks" id="checks-calibrate-stereo">${checkList('calibrate-stereo')}</div>
      <div class="task-bar">
        <button class="btn primary" id="cal-start" ${task && task.running || blocked ? 'disabled' : ''}><svg><use href="#i-play"/></svg><span>${esc(t('calStart'))}</span></button>
        <button class="btn danger" id="cal-stop" ${task && task.running ? '' : 'disabled'}><svg><use href="#i-stop"/></svg><span>${esc(t('recStop'))}</span></button>
        <span class="task-state">${task ? esc(taskLine(task)) : esc(t('notStarted'))}</span>
      </div>
      <div class="log-head"><h3>${esc(t('recLog'))}</h3><span class="mono">${task ? esc(task.log || '') : ''}</span></div>
      <pre class="log-box" id="cal-log">${task && task.lines.length ? esc(task.lines.join('\n')) : esc(t('recNoLog'))}</pre>
    </div>
    <!-- 装置检查 / 标定复检（2026-12-02）。
         Tk 双目窗的第 ① 步是「检查装置」、标定后还有「复检标定」，
         Electron 之前两个都没有 —— 用户说"功能没有原来的 tk 界面多"，
         这两条正是标准流程里绕不开的。两者都要**开相机真拍**，
         所以放在标定页：它们与标定共用棋盘参数。 -->
    <div class="panel">
      <div class="panel-head"><div><h2>${esc(t('rigCheckTitle'))}</h2><p>${esc(t('rigCheckSub'))}</p></div><span class="panel-tag">RIG</span></div>
      <div class="check-head"><h3>${esc(t('recPreflight'))}</h3><button class="btn small" id="rig-check">${esc(t('retry'))}</button></div>
      <div class="checks" id="checks-check-setup">${checkList('check-setup')}</div>
      <div class="task-bar">
        <button class="btn" id="setup-start" ${task && task.running ? 'disabled' : ''}><svg><use href="#i-target"/></svg><span>${esc(t('rigCheckStart'))}</span></button>
      </div>
      <div class="check-head"><h3>${esc(t('verifyTitle'))}</h3><button class="btn small" id="verify-check">${esc(t('retry'))}</button></div>
      <div class="checks" id="checks-verify-calibration">${checkList('verify-calibration')}</div>
      <div class="task-bar">
        <button class="btn" id="verify-start" ${task && task.running ? 'disabled' : ''}><svg><use href="#i-check"/></svg><span>${esc(t('verifyStart'))}</span></button>
        <span class="task-state">${task && (task.action === 'check-setup' || task.action === 'verify-calibration') ? esc(taskLine(task)) : esc(t('notStarted'))}</span>
      </div>
      <div class="cam-note">${esc(t('rigNeedsCam'))}</div>
    </div>
    <div class="panel">
      <div class="panel-head"><div><h2>${esc(t('stageRig'))}</h2><p>${esc(t('calQualityHint'))}</p></div></div>
      <div class="kv-list">${statusRows()}</div>
      <div class="health-note"><svg><use href="#i-warn"/></svg><span>${esc(t('calOverwrite'))}</span></div>
      <ol class="checklist"><li>${esc(t('calSelectPair'))}</li><li>${esc(t('calCols'))} / ${esc(t('calRows'))} / ${esc(t('calSquare'))}</li><li>${esc(t('calStart'))}</li></ol>
    </div>
    <div id="calib-d90-mount" class="wide"></div>`;
  if (window.Views && window.Views.calibrationD90) {
    window.Views.calibrationD90.render();
  }
}

function renderRealtime() {
  const stage = $('.stage[data-stage="realtime"]');
  if (!stage) return;
  const bound = (state.cameras && state.cameras.bound) || {};
  const cell = (role) => {
    const info = bound[role];
    const frame = previewFrame(role);
    const active = previewActive(role);
    return `<div class="live-cell">
      <div class="cam-frame small">
        <img data-preview-slot="${role}" class="${frame ? 'on' : ''}" ${frame ? `src="${frame}"` : ''} alt="">
        <div class="cam-empty ${frame ? 'hide' : ''}" data-preview-empty="${role}">
          <svg><use href="#i-camera"/></svg>
          <span>${state.preview.status[role] === 'opening' ? esc(t('prevOpening')) : (info ? esc(info.name || role) : esc(t('prevUnbound')))}</span>
        </div>
      </div>
      <div class="live-bar">
        <span class="role-pill ${info ? 'on' : ''}">${esc(role.toUpperCase())}</span>
        <span class="mono live-name">${info ? esc(info.name || '') : '—'}</span>
        <button class="btn small ${active ? 'danger' : ''}" data-preview-role="${role}" ${info ? '' : 'disabled'}>${esc(active ? t('prevStop') : t('prevStart'))}</button>
      </div>
    </div>`;
  };
  stage.innerHTML = `<div class="panel wide">
      <div class="panel-head"><div><h2>${esc(t('stagePreview'))}</h2><p>${esc(t('prevSub'))}</p></div><span class="panel-tag">${Object.keys(bound).length} / 3</span></div>
      <div class="live-grid">${cell('left')}${cell('right')}${cell('main')}</div>
      <div class="cam-note">${esc(t('prevNote'))}</div>
    </div>
    <div class="panel">
      <div class="panel-head"><div><h2>${esc(t('stageStatus'))}</h2><p>${esc(t('pageRealtimeSub'))}</p></div></div>
      <div class="kv-list">${statusRows()}</div>
      ${Object.keys(bound).length ? '' : `<div class="health-note"><svg><use href="#i-warn"/></svg><span>${esc(t('prevUnbound'))}</span></div>`}
    </div>`;
}

function renderViewer() {
  if (window.Views && window.Views.viewer3d) {
    window.Views.viewer3d.render();
    return;
  }
  const stage = $('.stage[data-stage="viewer3d"]');
  if (!stage) return;
  const sessions = state.data.sessions && Array.isArray(state.data.sessions.items)
    ? state.data.sessions.items : [];
  // 稳定类别优先（kind）；旧桥 payload 没有 kind 时回退到旧的 group 判据。
  const stereo = sessions.filter((s) => (s.kind ? s.kind === 'stereo' : s.group === 'stereo'));
  // 自动选「点最多」只在**点数已知**时进行：轻量首屏没有 traj_points，先展示完整
  // 列表、不替用户选；点数合并回来后再按点数选。用户已选（sessionRel 已设）则永不被覆盖。
  const known = stereo.filter((s) => typeof s.traj_points === 'number');
  if (!state.trajSession && known.length) {
    const withTraj = [...known].sort((a, b) => b.traj_points - a.traj_points)[0];
    state.trajSession = withTraj.rel;
    void loadTrajectory(withTraj.rel);
  }
  // 标签：点数未知显示「· 3D」，已知显示「· 3D N」，绝不用 0 冒充未知。
  const options = stereo.map((s) => {
    const suffix = s.has_traj3d
      ? (typeof s.traj_points === 'number' ? ` · 3D ${s.traj_points}` : ' · 3D')
      : '';
    return `<option value="${esc(s.rel)}" ${state.trajSession === s.rel ? 'selected' : ''}>${esc(s.id)}${suffix}</option>`;
  }).join('');
  const traj = state.traj;
  const meta = traj && traj.meta ? traj.meta : {};
  const baseline = meta.calibration && meta.calibration.baseline_mm != null
    ? `${Number(meta.calibration.baseline_mm).toFixed(1)} mm` : '—';
  stage.innerHTML = `<div class="panel wide">
      <div class="panel-head"><div><h2>${esc(t('stageTrajectory'))}</h2><p>${esc(t('tdCloudHint'))}</p></div><span class="panel-tag">3D</span></div>
      <div class="viewer-bar">
        <label>${esc(t('tdSelect'))}<select id="traj-session">${options || `<option value="">${esc(t('tdNoStereo'))}</option>`}</select></label>
        <button class="btn small" id="traj-load">${esc(t('tdLoad'))}</button>
        <button class="btn small primary" id="traj-rebuild" ${state.trajSession ? '' : 'disabled'}><svg><use href="#i-cube"/></svg><span>${esc(t('tdRebuild'))}</span></button>
        <span class="task-state" id="traj-state">${esc(traj && traj.present ? `${traj.total_points} ${t('tdPoints')} · ${meta.n_matched ?? '—'} ${t('tdMatched')}` : t('tdNoTraj'))}</span>
      </div>
      <div class="cloud-wrap"><canvas id="cloud" width="900" height="420"></canvas>
        ${traj && traj.present ? '' : `<div class="cloud-empty">${esc(t('tdNoTraj'))}</div>`}
      </div>
      <div class="cloud-stats">
        <div><span>${esc(t('tdCloudSize'))}</span><b class="mono">${traj ? traj.points.length : 0}</b></div>
        <div><span>${esc(t('tdPoints'))}</span><b class="mono">${traj ? traj.total_points : 0}</b></div>
        <div><span>${esc(t('tdMatched'))}</span><b class="mono">${meta.n_matched ?? '—'}</b></div>
        <div><span>${esc(t('tdBaseline'))}</span><b class="mono">${baseline}</b></div>
        <div><span>${esc(t('tdSession'))}</span><b class="mono">${esc(traj ? traj.session : '—')}</b></div>
      </div>
      <div class="log-head"><h3>${esc(t('recLog'))}</h3><span class="mono">${state.task && state.task.page === 'viewer3d' ? esc(state.task.log || '') : ''}</span></div>
      <pre class="log-box short" id="traj-log">${state.task && state.task.page === 'viewer3d' && state.task.lines.length ? esc(state.task.lines.join('\n')) : esc(t('recNoLog'))}</pre>
    </div>
    <div class="panel">
      <div class="panel-head"><div><h2>${esc(t('stageSelect'))}</h2><p>${esc(t('recentSessionsSub'))}</p></div></div>
      <div class="kv-list">${meta.created ? `<div class="kv-row"><span>${esc(t('created'))}</span><b class="mono">${esc(meta.created)}</b></div>` : ''}
        ${meta.unit ? `<div class="kv-row"><span>unit</span><b class="mono">${esc(meta.unit)}</b></div>` : ''}
        ${meta.coordinate_system ? `<div class="kv-row"><span>frame</span><b class="mono">${esc(meta.coordinate_system)}</b></div>` : ''}
        ${meta.sync ? `<div class="kv-row"><span>sync</span><b class="mono">${esc(meta.sync.method || '—')} ${meta.sync.confidence != null ? Number(meta.sync.confidence).toFixed(3) : ''}</b></div>` : ''}
      </div>
      ${sessionTable()}
    </div>`;
}

function renderStages() {
  renderCameras();
  renderCapture();
  renderCalibration();
  renderRealtime();
  renderViewer();
  renderData();
  renderSettings();
  if (window.Views && window.Views.profiles) window.Views.profiles.render();
  if (window.Views && window.Views.console) window.Views.console.render();
  if (window.Views && window.Views.mono) window.Views.mono.render();
  if (window.Views?.stereo) window.Views.stereo.render();
  if (window.Views?.help) window.Views.help.render();
}

function renderData() {
  // 数据管理页已由模块化视图 window.Views.data 接管（S3-C）：该视图自己渲染
  // .stage[data-stage="data"]，这里不再写旧内联面板，避免互相覆盖焦点与内容。
  if (window.Views && window.Views.data) return;
  const stage = $('.stage[data-stage="data"]');
  if (!stage) return;
  stage.innerHTML = `<div class="panel wide">
      <div class="panel-head"><div><h2>${esc(t('stageSessions'))}</h2><p>${esc(t('recentSessionsSub'))}</p></div><span class="panel-tag">${state.data.sessions ? state.data.sessions.total : 0}</span></div>
      <label class="side-search stage-search"><svg><use href="#i-search"/></svg><input id="stage-filter-data" type="search" placeholder="${esc(t('filterNav'))}"></label>
      ${sessionTable()}
    </div>
    <div class="panel">
      <div class="panel-head"><div><h2>${esc(t('stageGroups'))}</h2><p>${esc(t('pageDataSub'))}</p></div></div>
      ${groupCards()}
    </div>`;
}

function renderSettings() {
  const stage = $('.stage[data-stage="settings"]');
  if (!stage) return;
  const styleKey = `style${state.profile.preset.charAt(0).toUpperCase()}${state.profile.preset.slice(1)}`;
  stage.innerHTML = `<div class="panel">
      <div class="panel-head"><div><h2>${esc(t('stageRuntime'))}</h2><p>${esc(t('bridge'))}: ${esc(state.connected ? t('connected') : t('notConnected'))}</p></div></div>
      <div class="kv-list">${statusRows()}</div>
    </div>
    <div class="panel">
      <div class="panel-head"><div><h2>${esc(t('stagePrefs'))}</h2><p>${esc(t('openLauncherHint'))}</p></div></div>
      <div class="segmented large" id="settings-lang"><button data-lang="zh-CN" class="${state.lang === 'zh-CN' ? 'active' : ''}">中文</button><button data-lang="en-US" class="${state.lang === 'en-US' ? 'active' : ''}">English</button></div>
      <div class="kv-list pref-list">
        <div class="kv-row"><span>${esc(t('settingsStyle'))}</span><b>${esc(t(styleKey))}</b></div>
        <div class="kv-row"><span>${esc(t('settingsModules'))}</span><b>${state.profile.modules.length} / ${MODULES.length}</b></div>
      </div>
      <div class="settings-actions">
        <button class="btn" id="settings-launcher"><svg><use href="#i-grid"/></svg><span>${esc(t('openLauncher'))}</span></button>
        <button class="btn" id="settings-mode">${esc(t('switchModeNow'))}</button>
      </div>
      <div class="chart-box"><h3>${esc(t('sessionTrend'))}</h3>${sparkline((state.data.sessions && state.data.sessions.items) || [])}</div>
    </div>`;
}

let privilegeEvidence = null;
let privilegeRefreshing = false;
let privilegeRestartPending = false;

function privilegeLabel(snapshot) {
  const rank = snapshot?.integrity_rid;
  if (!Number.isInteger(rank) || rank < 0) return t('privUnknown');
  if (rank < 0x2000) return t('privLow');
  const level = snapshot.is_admin ? t('privAdmin') : t('privStandard');
  return `${level} · ${snapshot.integrity_label || rank}`;
}

async function refreshPrivilege() {
  if (privilegeRefreshing || !window.shell?.getPrivilegeInfo) return;
  privilegeRefreshing = true;
  try {
    const result = await window.shell.getPrivilegeInfo();
    privilegeEvidence = result?.ok ? result : null;
  } catch {
    privilegeEvidence = null;
  } finally {
    privilegeRefreshing = false;
    renderPrivilege();
  }
}

function renderPrivilege() {
  const main = privilegeEvidence?.main;
  const worker = privilegeEvidence?.worker;
  const image = privilegeEvidence?.image;
  const restartBlocked = !main?.is_admin && privilegeEvidence?.restart_blocked === true;
  const imageLow = image?.known && Number.isInteger(image.integrity_rid) &&
    image.integrity_rid >= 0 && image.integrity_rid < 0x2000;
  const mainLabel = privilegeLabel(main);
  const workerLabel = privilegeLabel(worker);
  const mainCell = $('#readiness-host');
  const workerCell = $('#readiness-python');
  const imageCell = $('#readiness-image');
  const restartCell = $('#readiness-restart');
  const center = $('#status-center');
  if (mainCell) mainCell.textContent = mainLabel;
  if (workerCell) workerCell.textContent = workerLabel;
  if (imageCell) {
    imageCell.textContent = imageLow ? t(image.inherited ? 'privImageLowInherited' : 'privImageLow')
      : image && !image.known ? t('privImageUnknown') : '';
    imageCell.hidden = !imageCell.textContent;
  }
  if (restartCell) {
    restartCell.textContent = restartBlocked ? t('privRestartImageLow') : '';
    restartCell.hidden = !restartBlocked;
  }
  if (center) center.textContent = `${t('privHost')} ${mainLabel} / ${t('privWorker')} ${workerLabel}`;

  const chip = $('#priv-chip');
  const label = $('#priv-label');
  if (!chip || !label) return;
  const canRestart = !restartBlocked && main?.integrity_rid >= 0 && !main.is_admin && main.can_elevate;
  chip.hidden = false;
  chip.disabled = !canRestart || privilegeRestartPending;
  label.textContent = privilegeRestartPending ? t('privRequesting')
    : restartBlocked ? t('privRestartLimited')
      : canRestart ? t('privRestart') : main?.is_admin ? t('privAdmin') : mainLabel;
  chip.title = restartBlocked ? t('privRestartImageLow') : mainLabel;
  chip.classList.toggle('unknown', restartBlocked || !(main?.integrity_rid >= 0));
}

function renderAll() {
  renderPrivilege();
  renderOverview();
  renderStages();
}

// ---------- 3D 点云 ----------
function cloudTransform(point, width, height, scale, center) {
  const { yaw, pitch, zoom } = state.view;
  let x = point[0] - center[0];
  let y = point[1] - center[1];
  let z = point[2] - center[2];
  const cy = Math.cos(yaw); const sy = Math.sin(yaw);
  const x1 = x * cy + z * sy;
  const z1 = -x * sy + z * cy;
  const cp = Math.cos(pitch); const sp = Math.sin(pitch);
  const y1 = y * cp - z1 * sp;
  const z2 = y * sp + z1 * cp;
  const size = Math.min(width, height) * 0.72 * zoom;
  return {
    x: width / 2 + (x1 / scale) * size,
    y: height / 2 - (y1 / scale) * size,
    depth: z2,
  };
}

function drawCloud() {
  if (window.Views && window.Views.viewer3d) {
    window.Views.viewer3d.redraw();
    return;
  }
  const canvas = $('#cloud');
  const traj = state.traj;
  if (!canvas || !traj || !traj.points || !traj.points.length) return;
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 900;
  const height = canvas.clientHeight || 420;
  if (!width || !height) return;
  if (canvas.width !== Math.round(width * dpr)) canvas.width = Math.round(width * dpr);
  if (canvas.height !== Math.round(height * dpr)) canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const points = traj.points;
  const bounds = traj.bounds || {};
  const lo = bounds.min || [0, 0, 0];
  const hi = bounds.max || [1, 1, 1];
  const center = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  const span = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-6);
  const scale = span / 2;

  // 网格地面（以 y 最小值作参考平面），给旋转一个空间参照。
  ctx.strokeStyle = 'rgba(120,140,180,.13)';
  ctx.lineWidth = 1;
  for (let i = -1; i <= 1; i += 1) {
    const a = cloudTransform([center[0] + i * scale, lo[1], center[2] - scale], width, height, scale, center);
    const b = cloudTransform([center[0] + i * scale, lo[1], center[2] + scale], width, height, scale, center);
    const c = cloudTransform([center[0] - scale, lo[1], center[2] + i * scale], width, height, scale, center);
    const d = cloudTransform([center[0] + scale, lo[1], center[2] + i * scale], width, height, scale, center);
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(c.x, c.y); ctx.lineTo(d.x, d.y); ctx.stroke();
  }

  // 坐标轴
  const origin = cloudTransform(center, width, height, scale, center);
  const axes = [
    [[center[0] + span, center[1], center[2]], 'X', '#f87171'],
    [[center[0], center[1] + span, center[2]], 'Y', '#34d399'],
    [[center[0], center[1], center[2] + span], 'Z', '#7c8cff'],
  ];
  axes.forEach(([point, label, color]) => {
    const end = cloudTransform(point, width, height, scale, center);
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(origin.x, origin.y); ctx.lineTo(end.x, end.y); ctx.stroke();
    ctx.font = '11px "Cascadia Mono", Consolas, monospace';
    ctx.fillText(label, end.x + 4, end.y + 4);
  });

  // 轨迹线（按帧序；未匹配点断开）
  ctx.strokeStyle = getComputedStyle($('#app'))
    .getPropertyValue('--accent').trim() || '#7c8cff';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  let drawing = false;
  points.forEach((p) => {
    const q = cloudTransform(p, width, height, scale, center);
    if (!p[3]) { drawing = false; return; }
    if (!drawing) { ctx.moveTo(q.x, q.y); drawing = true; } else { ctx.lineTo(q.x, q.y); }
  });
  ctx.stroke();

  // 点云
  points.forEach((p) => {
    const q = cloudTransform(p, width, height, scale, center);
    ctx.fillStyle = p[3] ? '#22d3ee' : 'rgba(139,152,177,.55)';
    ctx.beginPath();
    ctx.arc(q.x, q.y, p[3] ? 1.9 : 1.3, 0, Math.PI * 2);
    ctx.fill();
  });

  // 首尾标记
  const first = points.find((p) => p[3]);
  const last = [...points].reverse().find((p) => p[3]);
  [[first, '#34d399'], [last, '#fbbf24']].forEach(([point, color]) => {
    if (!point) return;
    const q = cloudTransform(point, width, height, scale, center);
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(q.x, q.y, 3.6, 0, Math.PI * 2); ctx.fill();
  });
}

// ---------- 任务控制 ----------
function taskLine(task) {
  if (!task) return t('notStarted');
  if (task.running) return `${task.title} · ${t('stateRunning')}`;
  if (task.exitCode == null) return `${task.title} · ${t('stateDone')}`;
  return `${task.title} · ${t('taskExit')} ${task.exitCode}`;
}

function paintTaskLog() {
  const task = state.task;
  if (!task) return;
  const map = {
    capture: { log: '#record-log', state: '#record-state' },
    calibration: { log: '#cal-log', state: null },
    viewer3d: { log: '#traj-log', state: '#traj-state' },
  };
  // 单目录制与双目录制同在录制页，但日志框不同（mono 面板自己那一格）。
  const slot = task.action === 'record-mono' && task.page === 'capture'
    ? { log: '#mono-log', state: '#mono-state' } : map[task.page];
  if (!slot) return;
  const box = $(slot.log);
  if (box) {
    box.textContent = task.lines.length ? task.lines.join('\n') : t('recWaiting');
    box.scrollTop = box.scrollHeight;
  }
  if (slot.state && $(slot.state)) $(slot.state).textContent = taskLine(task);
}

async function startTask(action, params, page, title) {
  const pre = await call('preflight', { action, params });
  state.preflight[action] = pre.ok ? pre.data : {
    ok: false,
    checks: [{ id: 'bridge', ok: false, detail: pre.error || 'bridge failed', hint: '' }],
  };
  renderStages();
  if (!pre.ok || !pre.data || !pre.data.ok) {
    toast(t('recBlocked'));
    return null;
  }
  const result = await call('start', { action, params });
  if (!result.ok || !result.data?.key) {
    const report = result.data?.data;
    if (Array.isArray(report?.checks)) {
      state.preflight[action] = report;
      renderStages();
    }
    toast(`${t('recFailed')} · ${result.error || result.data?.error || t('recBlocked')}`);
    return null;
  }
  state.task = {
    key: result.data.key, title: result.data.title || title,
    lines: [], running: true, exitCode: null, page,
    log: result.data.log, argv: result.data.argv, action,
  };
  renderStages();
  toast(t('recStarted'));
  void pollTask(result.data.key);
  return result.data;
}

async function pollTask(key) {
  if (!state.task || state.task.key !== key) return;
  const result = await call('tasklog', { key, tail: 240 });
  if (!state.task || state.task.key !== key) return;
  if (result.ok) {
    state.task.lines = result.data.lines || [];
    state.task.running = !!result.data.running;
    state.task.exitCode = result.data.exit_code;
    state.task.log = result.data.log || state.task.log;
    paintTaskLog();
    if (!state.task.running) {
      // 进程刚退出时 end 行可能还没落盘；再等一轮拿真实退出码，不把
      // 「还没写」显示成「完成」。
      if (state.task.exitCode == null && !state.task.rechecked) {
        state.task.rechecked = true;
        setTimeout(() => { void pollTask(key); }, 500);
        return;
      }
      const code = state.task.exitCode;
      toast(code === 0 ? t('recFinished') : `${t('recFailed')} · ${t('taskExit')} ${code}`);
      const finished = state.task;
      state.task = { ...finished, running: false };
      await loadAll(true, false);
      if (finished.action) {
        const params = finished.action === 'calibrate-stereo' ? calibParams()
          : finished.action === 'record-stereo' ? recordParams()
            : finished.action === 'record-mono' ? monoParams() : {};
        void call('preflight', { action: finished.action, params }).then((res) => {
          state.preflight[finished.action] = res.ok ? res.data : null;
          renderStages();
        });
      }
      if (finished.action === 'reconstruct' && state.trajSession) {
        await loadTrajectory(state.trajSession);
      }
      renderStages();
      return;
    }
  }
  setTimeout(() => { void pollTask(key); }, 1200);
}

async function stopTask() {
  if (!state.task || !state.task.running) return;
  const result = await call('stop', { key: state.task.key });
  if (result.ok && result.data.stopped) {
    toast(t('taskStopped'));
  } else {
    toast(`${t('taskStopFail')}: ${(result.data && result.data.error) || result.error || ''}`);
  }
}

function recordParams() {
  return {
    label: state.record.label, duration: state.record.duration,
    fps: state.record.fps, width: state.record.width, height: state.record.height,
  };
}

// 单目参数：`camera` 是**角色名**（main）或显式的 `id:<InstanceId>`。
// 后端 apps/tools/app_command.py `record-mono` 只需 `camera` + `duration`；
// fps/width/height 也一起给（后端会校验并透传给 record_mono.py）。
// ⚠️ 与双目一样**不许**传裸 PnP 位次：`id:` 前缀走的是
// `camera_registry.resolve_camera_arg()`，只有实测过 capture_index 才放行。
function monoParams() {
  const camera = (state.mono.device || '').trim() || state.mono.camera || 'main';
  return {
    camera, duration: state.record.duration,
    fps: state.record.fps, width: state.record.width, height: state.record.height,
  };
}

function calibParams() {
  return {
    pair: state.calib.pair, cols: state.calib.cols, rows: state.calib.rows,
    square: state.calib.square, force: state.calib.force ? '1' : '',
  };
}

/** 装置检查 / 标定复检的参数（2026-12-02 新增两个动作）。
 *
 * 两者都**要开相机**，与离线标定不同；棋盘规格直接复用标定页那三个输入 ——
 * 两处各存一份是最难查的错（拍图用 8×5，标定用 9×6，报错只说"找不到棋盘"）。
 */
function rigParams() {
  // 装置模式（parallel / angled）来自装置档案的状态，**没有就留空** ——
  // 留空等于"用脚本默认"，不要在这里猜一个 parallel（猜错会让 angled 装置
  // 按极线水平去找对应点，配对率恒 0 而不报错）。
  const st = (state.data && state.data.status) || {};
  const mode = String(st.stereo_mode || st.profile_mode || '').trim();
  return {
    cols: state.calib.cols, rows: state.calib.rows, square: state.calib.square,
    stereo_mode: (mode === 'parallel' || mode === 'angled') ? mode : '',
  };
}

/** 拍标定板图的参数（2026-11-29 新增动作，见 app_command._build）。 */
function capBoardParams() {
  const stage = $('#cap-stage');
  const target = $('#cap-target');
  return {
    // 阶段决定拍哪一段：left/right 是内参段，ref 是参考段，
    // dual_b 是双板模式的 B 板，ref_pair 是双板参考对。
    stage: stage ? stage.value : (state.calib.stage || 'left'),
    target: target ? target.value : (state.calib.capTarget || '20'),
    // 板规格与标定共用同一组值 —— 拍图和标定用不同板规格是最难查的错。
    cols: state.calib.cols, rows: state.calib.rows,
    square: state.calib.square,
  };
}

let preflightTimer = null;
function schedulePreflight(action, paramsFn) {
  clearTimeout(preflightTimer);
  preflightTimer = setTimeout(() => { void refreshChecks(action, paramsFn()); }, 450);
}

async function refreshChecks(action, params) {
  const result = await call('preflight', { action, params });
  state.preflight[action] = result.ok ? result.data : {
    ok: false,
    checks: [{ id: 'bridge', ok: false, detail: result.error || 'bridge failed', hint: '' }],
  };
  const box = $(`#checks-${action}`);
  if (box) box.innerHTML = checkList(action);
  // 只重画检查区，不动输入框（否则用户正在改参数就会被抢焦点）。
  const running = !!(state.task && state.task.running);
  const record = $('#record-start');
  const cal = $('#cal-start');
  const mono = $('#mono-start');
  if (record) record.disabled = running
    || state.preflight['record-stereo']?.ok === false;
  if (cal) cal.disabled = running
    || state.preflight['calibrate-stereo']?.ok === false;
  if (mono) mono.disabled = running
    || state.preflight['record-mono']?.ok === false;
}

async function bindCamera(role, identity) {
  const result = await call('pin-camera', { role, value: identity });
  if (!result.ok) {
    toast(`${t('camBindFail')}: ${result.error}`);
    return;
  }
  state.cameras = result.data.cameras;
  toast(`${t('camBindOk')} · ${role}`);
  renderCameras();
  syncCamerasModule();
  const status = await query('status');
  if (status.ok) {
    state.data.status = status.data;
    renderAll();
    if (state.preflight['record-stereo']) void refreshChecks('record-stereo', recordParams());
  }
}

// S4-A：相机模块已接管可见 stage。枚举/绑定变化后直接把权威快照推给它，
// 避免再发一次 camera.list 造成"数据回来了但 DOM 还是旧的"竞态。
function syncCamerasModule() {
  if (window.Views && window.Views.cameras) window.Views.cameras.render(state.cameras);
}

function openTaskConsole(key) {
  // 相机体检（doctor）任务后跳到任务控制台。console 公开契约没有按 key 选中任务的
  // 方法，进入后其 activate() 会拉取完整任务列表，doctor 任务可在表中查看；
  // 这里保留 key 以匹配宿主钩子签名。通用 viewer3d 跳转由共享 navigate 直接支持。
  void key;
  navigate('console');
}

// ---------- 事件 ----------
function bind() {
  $$('[data-nav]').forEach((button) => {
    button.addEventListener('click', () => navigate(button.dataset.nav));
  });
  // ⚠️ 这里**不**再单独给 `#lang-switch` 挂监听：语言按钮统一由下面
  // `document` 那条 `data-lang` 委托处理（顶栏与设置页共用），
  // 挂两处会让同一次点击跑两遍 setLang（→ 两次写盘 + 两次 toast）。
  $('#mode-chip').addEventListener('click', () => {
    setMode(state.mode === 'developer' ? 'user' : 'developer');
  });
  const privChip = $('#priv-chip');
  if (privChip) {
    privChip.addEventListener('click', async () => {
      if (privChip.disabled || privilegeRestartPending || !window.shell?.relaunchAsAdmin) return;
      privilegeRestartPending = true;
      renderPrivilege();
      try {
        const result = await window.shell.relaunchAsAdmin();
        if (!result?.ok) toast(t('privRestartFailed') + ' · ' + (result?.error || t('privUnknown')));
      } catch {
        toast(t('privRestartFailed'));
      } finally {
        privilegeRestartPending = false;
        renderPrivilege();
      }
    });
  }
  ['#top-theme', '#rail-theme'].forEach((selector) => {
    $(selector).addEventListener('click', () => {
      setTheme($('#app').dataset.theme === 'dark' ? 'light' : 'dark');
      persistShellPrefs();
    });
  });
  $('#collapse-sidebar').addEventListener('click', () => {
    $('#app').classList.add('sidebar-collapsed');
    persistShellPrefs();
  });
  $('#expand-sidebar').addEventListener('click', () => {
    $('#app').classList.remove('sidebar-collapsed');
    persistShellPrefs();
  });
  $('#nav-filter').addEventListener('input', (event) => {
    const q = event.target.value.trim().toLowerCase();
    $$('.nav-item').forEach((item) => {
      const label = item.querySelector('[data-i18n]');
      const text = (label ? label.textContent : '').toLowerCase();
      item.hidden = !!q && !text.includes(q) && !item.dataset.nav.includes(q);
    });
  });
  $('#global-search').addEventListener('keydown', (event) => {
    if (event.key !== 'Enter') return;
    const q = event.target.value.trim().toLowerCase();
    const hit = $$('.nav-item').find((item) => {
      if (item.hidden) return false;
      const label = item.querySelector('[data-i18n]');
      return label && label.textContent.toLowerCase().includes(q);
    });
    if (hit) { navigate(hit.dataset.nav); event.target.value = ''; }
  });
  document.addEventListener('keydown', (event) => {
    if (event.ctrlKey && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      $('#global-search').focus();
      return;
    }
    // S10-A：Ctrl+1..9 跳侧栏第 N 个视图，Ctrl+/ 打开帮助并聚焦搜索框。
    // 输入控件里不抢键，避免在输入框打字时误跳转。
    const target = event.target;
    if (target && target.closest
      && target.closest('input, textarea, select, [contenteditable]')) return;
    if (!event.ctrlKey || event.altKey || event.metaKey) return;
    const navOrder = ['overview', 'cameras', 'realtime', 'capture', 'calibration',
      'stereo', 'mono', 'profiles', 'viewer3d'];
    if (/^[1-9]$/.test(event.key)) {
      const view = navOrder[Number(event.key) - 1];
      if (view && NAV_KEYS[view]) {
        event.preventDefault();
        navigate(view);
      }
      return;
    }
    if (event.key === '/') {
      event.preventDefault();
      navigate('help');
      const focusHelp = () => {
        const helpSearch = $('#help-search');
        if (helpSearch) helpSearch.focus();
      };
      focusHelp();
      // 帮助页进入时会异步重建搜索框；等重绘完成再聚焦一次，避免抓到旧节点。
      void Promise.resolve(helpLoadPromise).then(focusHelp);
    }
  });
  $('#refresh-overview').addEventListener('click', () => { void refreshPrivilege(); });
  $$('[data-refresh], #refresh-overview').forEach((button) => {
    button.addEventListener('click', () => { void loadAll(); });
  });
  $('#refresh-cameras').addEventListener('click', () => { void loadCameras(false); });
  document.addEventListener('change', (event) => {
    if (event.target && event.target.id === 'prev-device') {
      state.preview.device = event.target.value;
    }
  });
  attachPreviewEvents();
  $('#open-logs').addEventListener('click', async () => {
    if (!window.shell) { toast(t('toastNoShell')); return; }
    const result = await window.shell.openPath('logs');
    toast(`${t('toastLogs')}: ${result.ok ? 'OK' : result.error}`);
  });
  $('#win-min').addEventListener('click', () => window.shell && window.shell.minimize());
  $('#win-max').addEventListener('click', () => window.shell && window.shell.maximize());
  $('#win-close').addEventListener('click', () => window.shell && window.shell.close());
  ['#top-launcher', '#rail-launcher'].forEach((selector) => {
    $(selector).addEventListener('click', openLauncher);
  });
  $('#launcher-close').addEventListener('click', closeLauncher);
  $('#launcher-enter').addEventListener('click', () => { void enterWorkspace(); });
  $('#launcher-reset').addEventListener('click', () => {
    state.launch.preset = 'industrial';
    state.launch.modules = new Set(MODULES);
    renderLauncher();
    applyStyle(STYLES.industrial);
  });
  document.addEventListener('click', (event) => {
    // 语言按钮：顶栏 `#lang-switch` 与设置页 `#settings-lang` 是**同一组**按钮
    // （都带 data-lang）。上一版只给 #lang-switch 挂了监听，设置页那两个按钮
    // 点了完全没反应 —— 这就是"死按钮"。这里统一按 data-lang 委托。
    const langButton = event.target.closest('#lang-switch button[data-lang], #settings-lang button[data-lang], button[data-lang]');
    if (langButton) { setLang(langButton.dataset.lang); return; }
    const style = event.target.closest('[data-style]');
    if (style) {
      state.launch.preset = style.dataset.style;
      applyStyle(STYLES[state.launch.preset]);
      renderLauncher();
      return;
    }
    const module = event.target.closest('[data-module]');
    if (module) {
      const name = module.dataset.module;
      if (state.launch.modules.has(name)) state.launch.modules.delete(name);
      else state.launch.modules.add(name);
      renderLauncher();
      return;
    }
    const preset = event.target.closest('[data-module-preset]');
    if (preset) {
      const kind = preset.dataset.modulePreset;
      const sets = {
        full: MODULES,
        capture: ['overview', 'cameras', 'capture', 'data', 'settings'],
        analysis: ['overview', 'calibration', 'viewer3d', 'data', 'settings'],
      };
      state.launch.modules = new Set(sets[kind] || MODULES);
      renderLauncher();
      return;
    }
    const qs = event.target.closest('[data-qs-nav]');
    if (qs) {
      const view = qs.dataset.qsView;
      if (view && NAV_KEYS[view]) navigate(view);
      return;
    }
    const goto = event.target.closest('[data-goto]');
    if (goto) { navigate(goto.dataset.goto); return; }
    const pair = event.target.closest('[data-pair]');
    if (pair) {
      state.calib.pair = pair.dataset.pair;
      renderCalibration();
      void refreshChecks('calibrate-stereo', calibParams());
      return;
    }
    const bindRole = event.target.closest('[data-bind-role]');
    if (event.target.closest('#camera-probe')) {
      // S4-A：体检抽屉归 Views.cameras 管，这里只委托，避免一次点击跑两遍
      // camera.probe（两个 doctor 任务 + 两条 toast）。
      if (window.Views && window.Views.cameras
          && typeof window.Views.cameras.runProbe === 'function') {
        void window.Views.cameras.runProbe();
      } else {
        void window.shell.daemonCall('camera.probe', {}).then((res) =>
          toast(res?.ok ? `相机体检已启动：${res.data.key}` : String(res?.error?.message || res?.error || '启动失败')));
      }
      return;
    }
    if (bindRole) {
      void bindCamera(bindRole.dataset.bindRole, bindRole.dataset.bindValue);
      return;
    }
    const previewDevice = event.target.closest('[data-preview-device]');
    if (previewDevice) {
      const identity = previewDevice.dataset.previewDevice;
      const device = ((state.cameras && state.cameras.devices) || [])
        .find((item) => item.identity === identity)
        || { order: Number(previewDevice.dataset.previewIndex) || 0, identity, name: '' };
      void startPreview('cameras', device);
      return;
    }
    const previewRole = event.target.closest('[data-preview-role]');
    if (previewRole) {
      const role = previewRole.dataset.previewRole;
      const info = state.cameras && state.cameras.bound ? state.cameras.bound[role] : null;
      if (!info) return;
      if (previewActive(role)) {
        void stopPreview(role);
      } else {
        // 传**角色名**而不是绑定时记下的 index（那是 PnP 位次）；
        // Python 侧按 capture_index 解析，绑过角色才有实测索引。
        void startPreview(role, { identity: info.identity, name: info.name }, role);
      }
      return;
    }
    // 常驻错误条的「知道了」：错误不是靠时间消失的，只由用户或重试清掉。
    const dismiss = event.target.closest('[data-preview-dismiss]');
    if (dismiss) {
      clearPreviewError(dismiss.dataset.previewDismiss);
      paintPreview(dismiss.dataset.previewDismiss);
      renderStages();
      return;
    }
    if (event.target.closest('#preview-start')) {
      const device = findCameraForPreview();
      if (device) void startPreview('cameras', device);
      else toast(t('camNone'));
      return;
    }
    if (event.target.closest('#preview-stop')) { void stopPreview('cameras'); return; }
    if (event.target.closest('#preview-snap')) {
      const device = findCameraForPreview();
      if (device) void snapshotPreview('cameras', device);
      else toast(t('camNone'));
      return;
    }
    // 录制页：先选单目/双目那一张卡，再只显示那一套参数。
    // 任务在跑时不许切（参数表会消失，正在跑的那条就找不到停止按钮了）。
    if (event.target.closest('[data-cap-mode]')) {
      const pick = event.target.closest('[data-cap-mode]').dataset.capMode;
      if (pick !== state.captureMode) {
        state.captureMode = pick === 'mono' ? 'mono' : 'stereo';
        renderAll();
      }
      return;
    }
    // 装置检查 / 标定复检（2026-12-02）：与 Tk 第 ① 步和"复检标定"对应。
    // 两者都真开相机，参数复用标定页的棋盘规格。
    if (event.target.closest('#rig-check')) { void refreshChecks('check-setup', rigParams()); return; }
    if (event.target.closest('#setup-start')) {
      void startTask('check-setup', rigParams(), 'calibration', t('rigCheckTitle')); return;
    }
    if (event.target.closest('#verify-check')) { void refreshChecks('verify-calibration', rigParams()); return; }
    if (event.target.closest('#verify-start')) {
      void startTask('verify-calibration', rigParams(), 'calibration', t('verifyTitle')); return;
    }
    if (event.target.closest('#record-check')) { void refreshChecks('record-stereo', recordParams()); return; }
    if (event.target.closest('#record-start')) {
      void startTask('record-stereo', recordParams(), 'capture', t('recordTitle')); return;
    }
    // 单目录制：与双目同一套 startTask（preflight → start → pollTask → stop）。
    if (event.target.closest('#mono-check')) { void refreshChecks('record-mono', monoParams()); return; }
    if (event.target.closest('#mono-start')) {
      void startTask('record-mono', monoParams(), 'capture', t('monoTitle')); return;
    }
    if (event.target.closest('#mono-stop')) { void stopTask(); return; }
    if (event.target.closest('#record-stop') || event.target.closest('#cal-stop')) { void stopTask(); return; }
    if (event.target.closest('#cap-check')) {
      void refreshChecks('capture-board', capBoardParams()); return;
    }
    if (event.target.closest('#cap-start')) {
      void startTask('capture-board', capBoardParams(), 'calibration',
                     t('capBoardTitle')); return;
    }
    if (event.target.closest('#cal-check')) { void refreshChecks('calibrate-stereo', calibParams()); return; }
    if (event.target.closest('#cal-start')) {
      void startTask('calibrate-stereo', calibParams(), 'calibration', t('calibrateTitle')); return;
    }
    if (event.target.closest('#traj-load')) {
      const select = $('#traj-session');
      if (select && select.value) {
        state.trajSession = select.value;
        void loadTrajectory(select.value);
      }
      return;
    }
    if (event.target.closest('#traj-rebuild')) {
      if (!state.trajSession) return;
      void startTask('reconstruct', { session: state.trajSession }, 'viewer3d', t('rebuildTitle'))
        .then((data) => { if (data) toast(t('tdRebuildStarted')); });
      return;
    }
    if (event.target.closest('#settings-launcher')) { openLauncher(); return; }
    if (event.target.closest('#settings-mode')) {
      setMode(state.mode === 'developer' ? 'user' : 'developer'); return;
    }
  });
  document.addEventListener('input', (event) => {
    const map = {
      'rec-label': ['record', 'label'], 'rec-duration': ['record', 'duration'],
      'rec-fps': ['record', 'fps'], 'rec-width': ['record', 'width'],
      'rec-height': ['record', 'height'], 'cal-cols': ['calib', 'cols'],
      'cal-rows': ['calib', 'rows'], 'cal-square': ['calib', 'square'],
    };
    const hit = map[event.target.id];
    if (hit) {
      state[hit[0]][hit[1]] = event.target.value;
      if (hit[0] === 'record' && hit[1] !== 'label') {
        if (state.captureMode === 'mono') schedulePreflight('record-mono', monoParams);
        else schedulePreflight('record-stereo', recordParams);
      } else if (hit[0] === 'calib') {
        schedulePreflight('calibrate-stereo', calibParams);
      }
      return;
    }
    if (event.target.id === 'stage-filter-capture' || event.target.id === 'stage-filter-data') {
      const panel = event.target.closest('.panel');
      const old = panel && panel.querySelector('.data-table, .empty-line');
      if (!old) return;
      const wrapper = document.createElement('div');
      wrapper.innerHTML = sessionTable(event.target.value);
      if (wrapper.firstElementChild) old.replaceWith(wrapper.firstElementChild);
    }
  });
  document.addEventListener('change', (event) => {
    if (event.target.id === 'cal-force') {
      state.calib.force = event.target.checked;
      void refreshChecks('calibrate-stereo', calibParams());
      return;
    }
    // 单目：换角色 / 换设备都立刻重跑预检（否则按钮状态会停在旧结论上）。
    if (event.target.id === 'mono-role') {
      state.mono.camera = event.target.value || 'main';
      state.mono.device = '';
      void refreshChecks('record-mono', monoParams());
      renderCapture();
      return;
    }
    if (event.target.id === 'mono-device') {
      state.mono.device = event.target.value || '';
      void refreshChecks('record-mono', monoParams());
      return;
    }
    if (event.target.id === 'traj-session') {
      state.trajSession = event.target.value;
      void loadTrajectory(event.target.value);
    }
  });
  if (!(window.Views && window.Views.viewer3d)) {
    const canvas = () => $('#cloud');
    let drag = null;
    document.addEventListener('mousedown', (event) => {
      if (event.target.id !== 'cloud') return;
      drag = { x: event.clientX, y: event.clientY };
    });
    document.addEventListener('mousemove', (event) => {
      if (!drag) return;
      state.view.yaw += (event.clientX - drag.x) * 0.01;
      state.view.pitch = Math.max(-1.4, Math.min(1.4,
        state.view.pitch - (event.clientY - drag.y) * 0.008));
      drag = { x: event.clientX, y: event.clientY };
      drawCloud();
    });
    document.addEventListener('mouseup', () => { drag = null; });
    document.addEventListener('wheel', (event) => {
      if (event.target.id !== 'cloud') return;
      event.preventDefault();
      state.view.zoom = Math.max(0.35, Math.min(3.2, state.view.zoom * (event.deltaY > 0 ? 0.92 : 1.08)));
      drawCloud();
    }, { passive: false });
    window.addEventListener('resize', () => drawCloud());
    if (canvas()) new ResizeObserver(() => drawCloud()).observe(canvas());
  }
}

function startClock() {
  const paint = () => {
    $('#clock').textContent = new Date().toLocaleTimeString('en-GB', { hour12: false });
  };
  paint();
  setInterval(paint, 1000);
}

// ---------- 烟雾测试 ----------
// CSP / 未捕获错误必须"零容忍"：style-src 'self' 下任何内联样式都会被浏览器
// 拒绝，页面看着正常但控制台已经红了一片；这里把证据收进 SMOKE_JSON。
const smokeViolations = [];
window.addEventListener('securitypolicyviolation', (event) => {
  smokeViolations.push(`CSP: ${event.violatedDirective || 'unknown'}`);
});
window.addEventListener('error', (event) => {
  smokeViolations.push(`uncaught: ${event.message || 'unknown'}`);
});

function smokeWait(ms) { return new Promise((resolve) => setTimeout(resolve, ms)); }

async function waitUntil(predicate, timeout = 5000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (predicate()) return true;
    await smokeWait(60);
  }
  return false;
}

async function runSmoke() {
  const results = [];
  const check = (name, condition) => results.push([name, !!condition]);
  const click = (selector) => {
    const element = $(selector);
    if (element) element.click();
    return !!element;
  };

  check('Python 桥返回真实会话',
    !!state.data.sessions && state.data.sessions.total > 0
    && $('#session-items').children.length > 0);
  check('真实状态卡显示 Python 版本',
    !!state.data.status && $('#python-value').textContent === state.data.status.python);
  check('DEV 面板显示自检进行中或结论',
    $('#dev-guard').textContent.trim() !== '—'
    && $('#dev-standards').textContent.trim() !== '—');

  // 启动器：样式预设 + 功能组合真的能改界面
  openLauncher();
  check('启动器列出 4 种样式', $$('#style-grid .style-card').length === 4);
  check(`启动器列出 ${MODULES.length} 个功能模块`, $$('#module-grid .module-chip').length === MODULES.length);
  click('[data-style="contrast"]');
  check('切换样式预设即时生效',
    $('#app').dataset.accent === 'amber' && $('#app').dataset.density === 'compact');
  click('[data-module="data"]');
  click('#launcher-enter');
  await waitUntil(() => $('#launcher').hidden === true);
  check('关闭功能模块后导航隐藏',
    $('.nav-item[data-nav="data"]').hidden === true
    && !$('.page[data-page="data"]').classList.contains('active'));
  openLauncher();
  click('[data-module="data"]');
  click('#launcher-enter');
  await waitUntil(() => $('#launcher').hidden === true);
  check('重新启用模块后导航恢复',
    $('.nav-item[data-nav="data"]').hidden === false);
  click('[data-style="industrial"]');

  // 相机：真实枚举 + 绑定入口
  await loadCameras();
  check('相机页显示真实设备',
    !!state.cameras && Array.isArray(state.cameras.devices)
    && $$('.device-row').length === state.cameras.devices.length);
  check('每台设备都有绑定按钮',
    $$('.device-row [data-bind-role="left"]').length === state.cameras.devices.length);
  // 预览入口必须存在（有没有相机都能判）；真出不出帧要机器上有相机，
  // 所以只在"已经有帧"时断言帧格式，不让 CI 因缺硬件红。
  check('相机页有实时预览入口',
    !!$('#preview-start') && !!$('img[data-preview-slot="cameras"]'));
  check('实时页有三路预览槽位',
    $$('.live-grid [data-preview-slot]').length === 3);
  click('.nav-item[data-nav="cameras"]');
  check('侧栏导航切到相机页',
    $('.page[data-page="cameras"]').classList.contains('active'));

  // 标定图像对
  await loadPairs();
  check('标定页读到真实图像对',
    !!state.pairs && state.pairs.total > 0 && $$('.pair-row').length > 0);

  // 录制预检：没有绑定相机时必须明确挡住，而不是假装能录
  const pre = await call('preflight', { action: 'record-stereo', params: recordParams() });
  check('录制预检返回结构化结论',
    pre.ok && pre.data && Array.isArray(pre.data.checks) && pre.data.checks.length >= 2);
  const boundCount = state.data.status ? state.data.status.camera_roles.length : 0;
  check('录制预检与相机绑定状态一致',
    pre.ok && pre.data && pre.data.checks.some((item) =>
      item.id === 'cameras-bound' && item.ok === (boundCount >= 2)));

  // 3D：真实 traj3d.json → 真实点云画布
  navigate('viewer3d');
  const sessions = state.data.sessions && state.data.sessions.items ? state.data.sessions.items : [];
  const withTraj = sessions.filter((item) => item.has_traj3d)
    .sort((a, b) => (Number(b.traj_points) || 0) - (Number(a.traj_points) || 0))[0];
  if (withTraj) await loadTrajectory(withTraj.rel);
  check('3D 页加载真实 traj3d.json',
    !!state.traj && state.traj.present === true
    && Array.isArray(state.traj.points) && state.traj.points.length > 0
    && window.Views.viewer3d.snapshot().pointCount === state.traj.points.length);
  const canvas = $('#cloud');
  check('3D 画布有尺寸并完成绘制',
    !!canvas && canvas.width > 100 && canvas.height > 100);
  check('3D 统计显示真实匹配帧',
    !!state.traj && state.traj.meta && Number(state.traj.meta.n_matched) > 0
    && $('.stage[data-stage="viewer3d"] .cloud-stats')?.textContent.includes(String(state.traj.meta.n_matched)));

  navigate('stereo');
  const method = $('.stage[data-stage="stereo"] [data-stereo-field="method"]');
  method.value = 'device90';
  method.dispatchEvent(new Event('change', { bubbles: true }));
  check('双目工作台 device90 显示专用输入并隐藏分化线',
    !!$('.stage[data-stage="stereo"] [data-stereo-field="axis"]')
    && !!$('.stage[data-stage="stereo"] [data-stereo-field="expected_baseline_mm"]')
    && ![...$('.stage[data-stage="stereo"]').querySelectorAll('label')]
      .some((label) => label.textContent.includes('分化线') && getComputedStyle(label).display !== 'none'));
  check('双目工作台容器选项齐全',
    ['auto', 'mp4', 'mkv', 'avi'].every((v) =>
      !!$(`.stage[data-stage="stereo"] [data-stereo-field="container"] option[value="${v}"]`)));
  check('双目工作台可强制采用标定结果',
    !!$('.stage[data-stage="stereo"] [data-stereo-field="force_save"]'));

  navigate('help');
  await window.Views.help.load();
  const originalHelpCount = $$('.stage[data-stage="help"] details').length;
  check('操作指南加载 Python 帮助词条', originalHelpCount > 0);
  const helpSearch = $('#help-search');
  helpSearch.value = '不存在的帮助词条__smoke__';
  helpSearch.dispatchEvent(new Event('input', { bubbles: true }));
  await new Promise((resolve) => setTimeout(resolve, 350));
  check('操作指南搜索过滤词条', originalHelpCount > 0 && $$('.stage[data-stage="help"] details').length === 0);

  navigate('cameras');
  check('相机管理有体检按钮', !!$('#camera-probe'));
  navigate('console');
  check('任务控制台渲染列表', !!$('.stage[data-stage="console"]') &&
    $('.stage[data-stage="console"]').textContent.includes('任务'));

  // 其它既有交互
  click('.nav-item[data-nav="capture"]');
  check('侧栏导航切到录制会话',
    $('.page[data-page="capture"]').classList.contains('active')
    && $('#crumb-current').textContent === t('navCapture'));
  check('会话页渲染真实会话表',
    !!$('.page[data-page="capture"] .data-table')
    && $$('.page[data-page="capture"] .data-row').length > 1);
  click('#lang-switch button[data-lang="zh-CN"]');
  check('语言按钮切到中文',
    state.lang === 'zh-CN' && $('[data-i18n="quickStart"]').textContent === '快速开始');
  if (state.mode !== 'developer') click('#mode-chip');
  check('DEV 模式显示诊断面板',
    state.mode === 'developer' && $('#dev-panel').hidden === false);
  click('#collapse-sidebar');
  check('侧栏可折叠', $('#app').classList.contains('sidebar-collapsed'));
  click('#expand-sidebar');
  check('侧栏可展开', !$('#app').classList.contains('sidebar-collapsed'));
  const themeBefore = $('#app').dataset.theme;
  click('#top-theme');
  check('顶栏切换主题生效', $('#app').dataset.theme !== themeBefore);
  click('#top-theme');
  click('.nav-item[data-nav="overview"]');
  check('可回到总览页', $('.page[data-page="overview"]').classList.contains('active'));
  navigate('viewer3d');
  drawCloud();
  $('#toast').classList.remove('show');

  // 单目录制必须有真实入口（此前 grep record-mono 在 app.js 里 = 0 命中，
  // UI 上完全录不了单目）。这里断言"入口存在 + 走的是真预检"，不假装能录。
  click('.nav-item[data-nav="capture"]');
  click('[data-cap-mode="mono"]');
  check('录制页有单目录制入口（选相机 + 时长 + 开始/停止）',
    !!$('#mono-start') && !!$('#mono-stop') && !!$('#mono-role')
    && !!$('#rec-duration'));
  const monoPre = await call('preflight', { action: 'record-mono', params: monoParams() });
  check('单目预检返回结构化结论（与后端同一条路）',
    monoPre.ok && monoPre.data && Array.isArray(monoPre.data.checks)
    && monoPre.data.checks.length >= 2);
  check('单目参数只给角色/身份，不含裸 PnP 位次',
    typeof monoParams().camera === 'string'
    && (/^(main|left|right)$/.test(monoParams().camera)
        || monoParams().camera.startsWith('id:')));

  // 语言按钮与写盘：设置页那两个按钮以前是死按钮（没有 data-lang 委托）。
  navigate('settings');
  check('设置页语言按钮存在', $$('#settings-lang button[data-lang]').length === 2);
  const langBefore = state.lang;
  click('#settings-lang button[data-lang="en-US"]');
  check('设置页语言按钮真的能切换（不是死按钮）',
    state.lang === 'en-US' && state.lang !== langBefore
    && $('#lang-switch button[data-lang="en-US"]').classList.contains('active'));
  click('#lang-switch button[data-lang="zh-CN"]');
  check('顶栏语言按钮仍然可用',
    state.lang === 'zh-CN'
    && $('#settings-lang button[data-lang="zh-CN"]').classList.contains('active'));
  // 写盘通道存在且真的被调过：--smoke 下主进程返回 persisted:false（不改机器偏好），
  // 但 ok:true 证明白名单 + 原子写这条路上真的通了。
  if (window.shell && window.shell.saveSetting) {
    const saved = await window.shell.saveSetting('language', 'zh-CN');
    check('语言写盘通道可用（config/language.txt）', !!(saved && saved.ok));
    const rejected = await window.shell.saveSetting('language', 'xx-YY');
    check('语言写盘拒绝白名单外的取值', !!(rejected && rejected.ok === false));
    const unknown = await window.shell.saveSetting('nope', 'zh-CN');
    check('写盘只认 language / mode 两个键', !!(unknown && unknown.ok === false));
  } else {
    check('语言写盘通道可用（config/language.txt）', false);
  }

  // 预览失败必须有**常驻**错误条（不是 2.8 秒就消失的 toast），且带下一步。
  state.preview.status['cameras'] = 'error';
  state.preview.errors['cameras'] = '采集索引未实测，拒绝打开相机。\n下一步：跑 identify 后重试。';
  renderCameras();
  check('预览失败显示常驻错误条（含红字原因）',
    !!$('[data-preview-error="cameras"]') && !!$('.cam-error pre'));
  check('常驻错误条带「下一步」与关闭按钮',
    !!$('.cam-error small') && !!$('[data-preview-dismiss="cameras"]'));
  check('空状态区分「打不开」与「没开始」',
    $('[data-preview-empty="cameras"]').classList.contains('hide'));
  // 关掉后必须真的消失（错误不靠时间消失，但用户能消）。
  click('[data-preview-dismiss="cameras"]');
  check('点「知道了」后错误条消失',
    !$('[data-preview-error="cameras"]') && !state.preview.errors['cameras']);

  // ---- S4-A：9 个迁移视图 End-to-End ----
  // 其余 4 个（stereo / help / viewer3d / cameras 入口）上面已覆盖，
  // 这里补齐 mono / Device90 / data / cameras / console / profiles 的真实交互。

  // ① 单目工作台
  navigate('mono');
  await waitUntil(() => !!$('#mono-cal-cols') && !!$('#mono-cal-rows') && !!$('#mono-cal-square'));
  check('单目工作台棋盘参数输入齐全',
    !!$('#mono-cal-cols') && !!$('#mono-cal-rows') && !!$('#mono-cal-square'));
  check('单目工作台广角/固定主点开关齐全',
    !!$('#mono-cal-wide[data-mono-field="calib.wide_angle"]')
    && !!$('#mono-cal-fixpp[data-mono-field="calib.fix_principal_point"]'));
  check('单目工作台容器选项齐全',
    ['auto', 'mp4', 'mkv', 'avi'].every((v) => !!$(`#mono-container option[value="${v}"]`)));
  check('单目工作台四个工具入口齐全',
    ['#mono-focal-start', '#mono-color-start', '#mono-analyze-start', '#mono-realtime-start']
      .every((selector) => !!$(selector))
    && ['单点焦距估计', '球体颜色标定', '离线视频分析', '实时单目跟踪']
      .every((label) => $('.stage[data-stage="mono"]').textContent.includes(label)));
  $('#mono-cal-cols').value = '9';
  $('#mono-cal-cols').dispatchEvent(new Event('input', { bubbles: true }));
  check('单目棋盘列数可编辑', $('#mono-cal-cols').value === '9');
  const wideBefore = $('#mono-cal-wide').checked;
  $('#mono-cal-wide').checked = !wideBefore;
  $('#mono-cal-wide').dispatchEvent(new Event('change', { bubbles: true }));
  check('单目广角开关可切换', $('#mono-cal-wide').checked !== wideBefore);

  // ② Device90 采集向导
  navigate('calibration');
  await waitUntil(() => !!$('#calib-d90-mount svg.d90-schematic'));
  check('Device90 向导显示方位示意图', !!$('#calib-d90-mount svg.d90-schematic'));
  check('Device90 步距输入为数字框',
    !!$('#d90-step') && $('#d90-step').type === 'number');
  check('Device90 初始状态显示待办',
    !!$('#calib-d90-mount .pill') && /待/.test($('#calib-d90-mount .pill').textContent));
  check('Device90 拍摄/重拍/推进/分段按钮齐全',
    ['#d90-capture', '#d90-retake', '#d90-advance', '#d90-finish', '#d90-switch', '#d90-create']
      .every((selector) => !!$(selector)));
  check('Device90 质检表与标定启动按钮存在',
    !!$('#calib-d90-mount table.d90-stations')
    && $('#calib-d90-mount table.d90-stations').textContent.includes('质检')
    && !!$('#d90-start'));
  $('#d90-step').value = '0.5';
  $('#d90-step').dispatchEvent(new Event('input', { bubbles: true }));
  check('Device90 步距可编辑', $('#d90-step').value === '0.5');

  // ③ 数据管理（daemon data.sessions.list / data.calibs.list）
  navigate('data');
  await window.Views.data.load(true);
  check('数据管理表从 daemon 拉取会话',
    !!$('#data-table') && $('#data-table').textContent.trim().length > 0
    && $$('#data-table .data-row').length > 0);
  for (const tab of ['all', 'stereo', 'archives', 'trash']) {
    const button = $(`[data-data-tab="${tab}"]`);
    if (button) button.click();
    const active = $(`[data-data-tab="${tab}"]`);
    check(`数据管理切到「${tab}」标签`,
      !!active && active.classList.contains('active') && !!$('#data-table'));
  }

  // ④ 相机管理：可见 Views.cameras 独占 stage
  await loadCameras();
  navigate('cameras');
  const camStage = $('#view-cameras-mount');
  check('相机模块接管可见 stage',
    !!camStage && camStage.classList.contains('stage')
    && camStage.dataset.stage === 'cameras' && !camStage.hidden
    && !!camStage.querySelector('.cm-shell'));
  check('可见相机页显示真实设备行',
    state.cameras && state.cameras.devices.length > 0
    && $$('.stage[data-stage="cameras"] .device-row:not(.gentl-row)').length
      === state.cameras.devices.length);
  check('每台真实设备都有三个角色绑定按钮',
    $$('.stage[data-stage="cameras"] .device-row:not(.gentl-row) [data-bind-role="left"]').length
      === state.cameras.devices.length);
  const gentlCount = (state.cameras.gentl && Array.isArray(state.cameras.gentl.devices)
    ? state.cameras.gentl.devices : []).length;
  check('GenTL 序列号徽标与设备数一致',
    $$('.stage[data-stage="cameras"] .gentl-row .cm-serial-badge').length === gentlCount);
  check('相机页角色摘要与体检抽屉齐全',
    $$('.stage[data-stage="cameras"] .cm-role-chip').length === 3
    && !!$('#camera-probe') && !!$('.cm-probe-toggle'));
  click('#camera-probe');
  await waitUntil(() => !!$('.stage[data-stage="cameras"] [data-probe-console]'), 10000);
  check('相机体检抽屉渲染 doctor 记录与控制台跳转',
    !!$('.stage[data-stage="cameras"] [data-probe-console]')
    && !!$('.stage[data-stage="cameras"] .cm-probe-entry'));
  check('相机页实时预览槽与入口齐全',
    !!$('#prev-device') && !!$('#preview-start')
    && !!$('.stage[data-stage="cameras"] img[data-preview-slot="cameras"]'));

  // ⑤ 任务控制台
  navigate('console');
  await window.Views.console.load(true);
  check('任务控制台渲染任务表',
    !!$('#console-table') && $('#console-table').textContent.trim().length > 0);
  for (const filter of ['all', 'running', 'done', 'failed']) {
    const button = $(`[data-console-filter="${filter}"]`);
    if (button) button.click();
    const active = $(`[data-console-filter="${filter}"]`);
    check(`任务控制台筛选「${filter}」`,
      !!active && active.classList.contains('active') && !!$('#console-table'));
  }
  $('#console-search').value = '__smoke__';
  $('#console-search').dispatchEvent(new Event('input', { bubbles: true }));
  check('任务控制台搜索框可输入并重绘',
    $('#console-search').value === '__smoke__' && !!$('#console-table'));

  // ⑥ 装置档案（第 9 个迁移视图）
  navigate('profiles');
  check('装置档案页渲染档案列表',
    !!$('.stage[data-stage="profiles"]')
    && $('.stage[data-stage="profiles"]').textContent.trim().length > 0);

  check('无内联样式（CSP style-src self）', $$('[style]').length === 0);
  check('无 CSP 违规或未捕获错误', smokeViolations.length === 0);

  window.__SMOKE__ = {
    done: true,
    ok: results.every((entry) => entry[1]),
    results,
    lang: state.lang,
    mode: state.mode,
    theme: $('#app').dataset.theme,
    preset: state.profile.preset,
    modules: state.profile.modules.length,
    sessions: state.data.sessions ? state.data.sessions.total : -1,
    cameras: state.cameras ? state.cameras.devices.length : -1,
    pairs: state.pairs ? state.pairs.total : -1,
    points: state.traj ? state.traj.points.length : -1,
    trajSession: state.trajSession,
    trajTotal: state.traj ? state.traj.total_points : -1,
    trajKeys: state.traj ? Object.keys(state.traj) : [],
    mono: (() => { const p = monoParams(); return { camera: p.camera, duration: p.duration }; })(),
  };
}

async function init() {
  if (window.shell) {
    try {
      state.info = await window.shell.getInfo();
      setLang(state.info.language, true);
      setMode(state.info.mode, true);
      $('#version').textContent = `v${state.info.version}`;
    } catch {
      // 桥失败时保留安全默认，界面仍可用
    }
    try {
      const profile = await window.shell.getProfile();
      if (profile) {
        const preset = STYLES[profile.preset] ? profile.preset : 'industrial';
        state.profile = { preset, modules: profile.modules || [...MODULES] };
      }
    } catch {
      // 读不到偏好就用默认组合
    }
    // S10-A：恢复外壳偏好。preset / enabledModules 覆盖启动器档案，
    // theme / sidebarCollapsed 在 applyProfile 之后再落地。
    try {
      if (window.shell.readShellPrefs) {
        const prefs = await window.shell.readShellPrefs();
        if (prefs && typeof prefs === 'object') {
          if (STYLES[prefs.preset]) state.profile.preset = prefs.preset;
          if (Array.isArray(prefs.enabledModules) && prefs.enabledModules.length) {
            state.profile.modules = prefs.enabledModules.filter((name) => MODULES.includes(name));
          }
          restoredShellPrefs = {
            theme: prefs.theme,
            sidebarCollapsed: !!prefs.sidebarCollapsed,
          };
        }
      }
    } catch {
      // 读不到外壳偏好就用界面默认，不阻断启动
    }
  }
  applyProfile(state.profile);
  if (restoredShellPrefs) {
    if (restoredShellPrefs.theme === 'dark' || restoredShellPrefs.theme === 'light') {
      setTheme(restoredShellPrefs.theme);
    }
    if (restoredShellPrefs.sidebarCollapsed) $('#app').classList.add('sidebar-collapsed');
  }
  shellPrefsReady = true;
  const viewCtx = {
    getLang: () => state.lang,
    toast,
    navigate,
    getSessions: () => (state.data.sessions && Array.isArray(state.data.sessions.items)
      ? state.data.sessions.items : []),
    getTask: () => state.task,
    reconstruct: (sessionRel) => {
      if (!sessionRel) return;
      state.trajSession = sessionRel;
      void startTask('reconstruct', { session: sessionRel }, 'viewer3d', t('rebuildTitle'))
        .then((data) => { if (data) toast(t('tdRebuildStarted')); });
    },
    onTrajectoryLoaded: (sessionRel, data) => {
      state.trajSession = sessionRel;
      state.traj = data;
    },
    onChanged: () => { void loadAll(true, false); },
    onDaemonActivity: () => { void refreshDaemonPill(); },
  };
  if (window.Views && window.Views.profiles) window.Views.profiles.init(viewCtx);
  if (window.Views && window.Views.console) window.Views.console.init(viewCtx);
  if (window.Views && window.Views.calibrationD90) window.Views.calibrationD90.init(viewCtx);
  if (window.Views && window.Views.mono) window.Views.mono.init(viewCtx);
  if (window.Views && window.Views.viewer3d) window.Views.viewer3d.init(viewCtx);
  if (window.Views?.stereo) window.Views.stereo.init(viewCtx);
  if (window.Views?.help) window.Views.help.init(viewCtx);
  if (window.Views && window.Views.data) window.Views.data.init(viewCtx);
  if (window.Views && window.Views.cameras) {
    // S4-A：#view-cameras-mount 现在就是可见的 .stage[data-stage="cameras"]。
    // 宿主把预览状态与 i18n 通过钩子交给模块，预览错误条 / 空状态文案与
    // 原 app.js 逻辑逐字一致，DOM 契约仍由 app.js 的委托事件消费。
    const camerasMount = $('#view-cameras-mount');
    window.Views.cameras.init(
      {
        ...viewCtx,
        mount: camerasMount,
        openTaskConsole,
        t,
        getPreviewState: (slot) => ({
          status: state.preview.status[slot] || '',
          error: state.preview.errors[slot] || '',
          frame: previewFrame(slot),
          active: !!state.preview.active[slot],
        }),
      },
      camerasMount,
    );
  }
  bind();
  applyI18n();
  navigate('overview');
  startClock();

  void refreshPrivilege();
  const params = new URLSearchParams(location.search);
  const smoke = params.has('smoke');
  const startPage = params.get('page');
  if (smoke || (startPage && NAV_KEYS[startPage])) {
    // 自动化 / 单页截图：跳过启动器，直接把数据与目标页准备好。
    state.booted = true;
    state.launcherMandatory = false;
    $('#launcher').hidden = true;
    await loadAll(true, false);
    // 先切页再拉相机 / 标定对：相机枚举本机实测 ~3s，不该让页面停在总览等它。
    navigate(startPage && NAV_KEYS[startPage] ? startPage : 'overview');
    void loadDiagnostics();
    await Promise.all([loadCameras(), loadPairs()]);
    if (params.get('preview')) {
      // 截图/联调用：直接开预览证明"画面真的能出来"。
      // 值可以是相机编号（--preview=2）；'1' 表示第一台。
      const raw = params.get('preview');
      const list = state.cameras && state.cameras.devices
        ? state.cameras.devices : [];
      const wanted = Number(raw);
      const device = (raw !== '1' && Number.isFinite(wanted)
        ? list.find((item) => item.order === wanted) : null) || list[0] || null;
      if (device) void startPreview('cameras', device);
    }
    if (smoke) setTimeout(() => { void runSmoke(); }, 150);
    return;
  }
  openLauncher();
}

init().catch((error) => {
  // 初始化失败时至少留一条可查的记录；界面本身保持当前布局，不白屏。
  console.error('workspace init failed', error);
});
