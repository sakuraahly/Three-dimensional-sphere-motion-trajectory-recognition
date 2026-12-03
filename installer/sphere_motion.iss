; ===========================================================================
; 球形物体三维运动轨迹识别 —— Windows 安装程序（Inno Setup 6）
;
; 由 installer\build_installer.bat 一键编译；payload 来自
; apps\tools\make_clean_bundle.py 的纯净包 + launcher.exe + 内嵌 Python 运行时。
;
; 设计原则（别改错）：
;   1. 装到用户级 Programs（{userpf}\SphereMotion，C 盘、免管理员、无 UAC）；
;      不写 Program Files，避免运行时无法写 data/config；
;   2. 卸载用 Inno 自带卸载器（可靠、可回滚），卸载时让用户选择
;      「只删程序」或「程序+用户数据」；uninstall.bat 只作为文件保留给
;      高级用户，不作为卸载入口 —— 两套删除逻辑并存必然打架；
;   3. 安装向导里让用户选解释器：默认用安装包自带的 Python 3.14（开箱即用，
;      不用自己装 Python），也可选本机已有 python.exe。选定后写入
;      config/python_env.txt —— 与 setup_env.py 的 write_pointer 同格式，
;      Go launcher / bat / Python 三方同读这一份真相；
;   4. 内嵌运行时按选择装：选"自带"才复制到 {localappdata}\SphereMotion\runtime
;      （几百 MB，固定 C: 盘；Windows 相机权限会拒绝非系统盘进程），
;      选"自己的"就不复制，避免白占磁盘。
; ===========================================================================

#define AppName "球形物体三维运动轨迹识别"
#define AppVer "0.3.4"
#define Publisher "SphereMotion"
#define AppId "6E4A1B7C-2D9F-4A3E-9B11-5C8D7E2F0A44"
; ISCC 把脚本所在目录（installer\）当相对路径基准，回退一层到仓库根。
#define StageDir "..\outputs\release_stage"
#define OutDir "..\outputs\releases"
#define OutBase "SphereMotion-" + AppVer + "-setup"
#define PointerRel "config\python_env.txt"

[Setup]
AppId={#AppId}
AppName={#AppName}
AppVersion={#AppVer}
AppPublisher={#Publisher}
; {userpf} = C:\Users\<用户>\AppData\Local\Programs（用户级“Programs”）。
; 不写死盘符；管理员模式也不改这里，保持可预测。
DefaultDirName={userpf}\SphereMotion
DefaultGroupName={#AppName}
OutputDir={#OutDir}
OutputBaseFilename={#OutBase}
Compression=lzma2/max
SolidCompression=yes
; 免管理员：不写 Program Files、不写 HKLM
PrivilegesRequired=lowest
SetupIconFile={#StageDir}\native\launcher\icon.ico
; 用 app.ico 而不是 launcher.exe：launcher.exe 可能是上一版编译的（嵌入旧标志），
; 快捷方式（[Icons] 三处）已经统一指 app.ico，卸载项必须同口径。
UninstallDisplayIcon={app}\assets\icons\app.ico
ShowLanguageDialog=no
LanguageDetectionMethod=locale
DisableDirPage=auto
; ---------- 覆盖升级（2026-11-25）----------
; 同一 AppId 视为"同一产品的不同版本"：直接装进上一次的目录，
; 不新开一份、不弹"已安装"拦截。用户数据（config / data / logs /
; outputs / models）不在 [InstallDelete] 里，升级时原样保留；
; 代码目录先删后装，新版本删掉的文件不会残留成"幽灵模块"。
UsePreviousAppDir=yes
UsePreviousGroup=yes
UsePreviousTasks=yes
UsePreviousLanguage=yes
; 升级时如果程序还开着，让安装器请求它退出，否则 .pyd/.exe 被占用会写不进去。
CloseApplications=yes
RestartApplications=no
; 需要展示自定义向导页（单选项 + 文件选择），不能用 /VERYSILENT 时静默跳过
; —— 但 silent 安装时 NextButtonClick 仍会被调用，默认值可用。

[Languages]
; 中文语言文件随仓库提供（installer/ChineseSimplified.isl，来自 jrsoftware/issrc），
; 构建机不需要另外安装 Inno 语言包。英文保留为回退。
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "chinesesimplified"; MessagesFile: "ChineseSimplified.isl"

[Tasks]
; 桌面快捷方式默认**不勾选**：安装器不该往桌面塞东西，用户要就自己勾。
; 开始菜单默认勾选（卸载入口在那里，没有它用户找不到怎么卸）。
Name: "desktopicon"; Description: "创建桌面快捷方式 / Create desktop shortcut"; GroupDescription: "快捷方式 / Shortcuts:"; Flags: unchecked
Name: "startmenu"; Description: "创建开始菜单快捷方式 / Create Start Menu shortcuts"; GroupDescription: "快捷方式 / Shortcuts:"; Flags: checkedonce

[Files]
; 源码 + 文档 + 标定板 + launcher.exe（永远装）
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "runtime\*"
; 内嵌 Python 运行时：只有用户选"用自带的"才复制（几百 MB，按需）。
; **必须放 C: 盘**：Windows 相机权限在部分机器上会拒绝 D: 等非系统盘上的进程，
; MSMF/DSHOW 都会报“can't be used to capture by index”（内置相机也一样）。
; 应用本身允许装在其他盘，但 Python 进程固定到 {localappdata}（默认 C:）。
;
; `uninsneveruninstall`（0.3.4 补，别删）：Inno 默认会删掉自己安装过的**全部**
; 文件，那条规则会越过 [Code] 的勾选逻辑，让卸载页的「删除内嵌 Python 运行时」
; 勾了没勾都一样。加了它，安装器不再自动删 runtime，删不删只由
; CurUninstallStepChanged 里的 DelTree(DeleteRuntime) 决定 —— 勾选语义才成立。
Source: "{#StageDir}\runtime\*"; DestDir: "{localappdata}\SphereMotion\runtime"; Flags: ignoreversion recursesubdirs createallsubdirs uninsneveruninstall; Check: WantBundledPython

[Icons]
; 快捷方式图标显式指向应用母版：launcher.exe 可能是上一版编译的（嵌入的是旧标志），
; 不写 IconFilename 就会出现"桌面一个样、窗口另一个样"（2026-11-28 用户报图标没改）。
Name: "{group}\{#AppName}"; Filename: "{app}\launcher.exe"; IconFilename: "{app}\assets\icons\app.ico"; Tasks: startmenu
Name: "{group}\安装环境与依赖"; Filename: "{app}\install.bat"; IconFilename: "{app}\assets\icons\app.ico"; Tasks: startmenu
Name: "{group}\卸载"; Filename: "{uninstallexe}"; Tasks: startmenu
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\launcher.exe"; IconFilename: "{app}\assets\icons\app.ico"; Tasks: desktopicon

[Run]
; 完成后可选打开说明书（不强制启动 GUI）。
; README.md 是 Markdown，Windows 没有默认关联时直接 ShellExecute 会报
; “打不开/选择应用”。用 notepad 显式打开，保证任何新机器都能看。
Filename: "notepad.exe"; Parameters: """{app}\README.md"""; Description: "查看快速开始说明 / View quick start"; Flags: postinstall skipifsilent unchecked

[InstallDelete]
; 覆盖升级：先删旧**代码**目录，避免新版本已删掉的文件残留。
; 明确不在这里列 config / data / logs / outputs / models —— 那是用户资产，
; 升级必须原样保留（0.3.2 起写死这条边界，见 docs/安装包制作与交接.md）。
Type: filesandordirs; Name: "{app}\apps"
Type: filesandordirs; Name: "{app}\src"
; 清理 Phase 4 之前位于根目录的旧包目录（覆盖升级时避免与 src/ 下新包冲突）
Type: filesandordirs; Name: "{app}\sphere_tracker"
Type: filesandordirs; Name: "{app}\calib"
Type: filesandordirs; Name: "{app}\stereo"
Type: filesandordirs; Name: "{app}\docs"
Type: filesandordirs; Name: "{app}\installer"
Type: filesandordirs; Name: "{app}\tests"
Type: filesandordirs; Name: "{app}\native"
Type: filesandordirs; Name: "{app}\assets"
Type: files; Name: "{app}\run.bat"
Type: files; Name: "{app}\install.bat"
Type: files; Name: "{app}\uninstall.bat"
Type: files; Name: "{app}\launcher.exe"
Type: files; Name: "{app}\README.md"
Type: files; Name: "{app}\LICENSE"
Type: files; Name: "{app}\pyproject.toml"
Type: files; Name: "{app}\requirements.txt"
Type: files; Name: "{app}\requirements-ai.txt"
Type: files; Name: "{app}\requirements-mvs.txt"
Type: files; Name: "{app}\environment.yml"
; 旧版本把 runtime 放在 {app}；升级时清掉，避免 D: 上的旧 Python 被误用。
Type: filesandordirs; Name: "{app}\runtime"

[UninstallDelete]
; 运行时不是无条件删：卸载勾选页的「删除内嵌 Python 运行时」控制
; [Code] 里的 DelTree；不勾选就保留。
; 清理运行期在 {app} 内生成的残留（__pycache__、可编辑安装 .egg-info、本地 .venv 等）；
; 用户数据目录（config / data / logs / outputs / models）仍由 CurUninstallStepChanged 按勾选控制。
Type: filesandordirs; Name: "{app}\src\*.egg-info"
Type: filesandordirs; Name: "{app}\src"
Type: filesandordirs; Name: "{app}\apps"
Type: filesandordirs; Name: "{app}\tests"
Type: filesandordirs; Name: "{app}\installer"
Type: filesandordirs; Name: "{app}\.venv"

[Code]
// ---------------------------------------------------------------------------
// 解释器选择：两个标准向导页 + 写环境指针。
// 用 CreateInputOptionPage / CreateInputFilePage / ShouldSkipPage /
// NextButtonClick / CurStepChanged 全部是 Inno 6 官方 API（见 is6help）。
// ---------------------------------------------------------------------------
var
  ChoicePage: TInputOptionWizardPage;
  PathPage: TInputFileWizardPage;
  ChosenPython: String;
  ChosenKind: String;
  // 本次向导里用户是否**主动改过**解释器页。默认 False。
  // 覆盖升级时默认走「自带」；不记这个标志就会把用户上次选的
  // conda/外部解释器静默改回 bundled（0.3.4 修的就是这个）。
  InterpTouched: Boolean;
  // 解释器页是否已按磁盘上的旧选择预选过（只预选一次）。
  InterpSeeded: Boolean;
  // 磁盘上已有指针的 kind/python，用于判断"用户到底改了没有"。
  OldKind: String;
  OldPython: String;
  DeleteData: Boolean;
  DeleteConfig: Boolean;
  DeleteLogs: Boolean;
  DeleteOutputs: Boolean;
  DeleteRuntime: Boolean;

function IsChinese: Boolean;
begin
  Result := ActiveLanguage = 'chinesesimplified';
end;

// 单选页本身在 Inno 6 里**没有** OnClick 事件（那是 TNewCheckBox 等控件的属性），
// 所以"用户是否动过解释器页"不能靠页面点击事件记。这里用两条标准事件凑出来，
// 语义等价且都走官方 API：
//   1. CurPageChanged：解释器页第一次显示时，把磁盘上已有的
//      config\python_env.txt 预选进向导 —— 于是"默认值"=「用户上次的选择」，
//      升级时一路 Next 不会改变任何东西；
//   2. NextButtonClick：对比"向导当前选择"与"磁盘旧值"，只要不同就置位
//      InterpTouched。删掉/没动过 → 不置位。
// ssPostInstall 再按这个标志决定写不写，见 CurStepChanged。
procedure InitializeWizard;
begin
  // 默认 False：首次安装、静默安装、一路 Next 都不算"用户改过解释器"。
  InterpTouched := False;
  InterpSeeded := False;

  // 单选页：绑在"选择安装位置"之后。Exclusive=True → 单选按钮。
  if IsChinese then
  begin
    ChoicePage := CreateInputOptionPage(wpSelectDir,
      'Python 运行环境',
      '选择要使用的 Python 解释器',
      '安装包自带可用的 Python 3.14 运行时和全部依赖（OpenCV、NumPy、' +
        'SciPy、Tkinter）。也可以使用本机已经安装的 Python。' +
        '之后可以编辑 config\python_env.txt 更改。',
      True, False);
    ChoicePage.Add('使用安装包自带的 Python 3.14（推荐，无需另外安装）');
    ChoicePage.Add('使用本机已安装的 Python 解释器');
    ChoicePage.SelectedValueIndex := 0;

    PathPage := CreateInputFilePage(ChoicePage.ID,
      '选择 Python 解释器',
      '定位 python.exe',
      '选择要使用的 python.exe。它必须能够 import cv2 和 numpy。');
    PathPage.Add('python.exe：', 'Python executable|python.exe|All files|*.*', '.exe');
  end
  else
  begin
    ChoicePage := CreateInputOptionPage(wpSelectDir,
      'Python runtime',
      'Choose which Python interpreter to use',
      'This package includes a ready-to-use Python 3.14 runtime with all dependencies ' +
        '(OpenCV, NumPy, SciPy, Tkinter). You may also use a Python already installed ' +
        'on this computer. You can change this later by editing config\python_env.txt.',
      True, False);
    ChoicePage.Add('Use the bundled Python 3.14 (recommended, nothing else to install)');
    ChoicePage.Add('Use a Python interpreter already installed on this computer');
    ChoicePage.SelectedValueIndex := 0;

    PathPage := CreateInputFilePage(ChoicePage.ID,
      'Select Python interpreter',
      'Locate python.exe',
      'Select the python.exe to use. It must be able to import cv2 and numpy.');
    PathPage.Add('python.exe:', 'Python executable|python.exe|All files|*.*', '.exe');
  end;
  PathPage.Values[0] := '';
end;

// 选"自带的"时跳过文件选择页。
function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := False;
  if (PageID = PathPage.ID) and (ChoicePage.SelectedValueIndex = 0) then
    Result := True;
end;

// [Files] 的 Check：选"自带的"才复制 runtime\。
function WantBundledPython: Boolean;
begin
  Result := ChoicePage.SelectedValueIndex = 0;
end;

// ---------------------------------------------------------------------------
// 指针文件读写：覆盖升级必须**保留**用户上次的解释器选择。
// 协议与 apps/setup_env.py 的 parse_pointer 一致：跳过 # 注释，认 `key=value`。
// ---------------------------------------------------------------------------
function PointerPath: String;
begin
  Result := ExpandConstant('{app}\' + '{#PointerRel}');
end;

function ReadPointerKey(const Path, Key: String): String;
var
  lines: TStringList;
  i, eq: Integer;
  line: String;
begin
  Result := '';
  if not FileExists(Path) then Exit;
  lines := TStringList.Create;
  try
    lines.LoadFromFile(Path);
    for i := 0 to lines.Count - 1 do
    begin
      line := Trim(lines[i]);
      if (line = '') or (Copy(line, 1, 1) = '#') then Continue;
      eq := Pos('=', line);
      if eq < 2 then Continue;
      if CompareText(Trim(Copy(line, 1, eq - 1)), Key) = 0 then
      begin
        Result := Trim(Copy(line, eq + 1, Length(line)));
        Exit;
      end;
    end;
  finally
    lines.Free;
  end;
end;

// 把磁盘上已有的选择预选进向导 —— 关键一步：升级时"默认值"就等于
// 用户上次的选择，"一路 Next"因此不会改变任何东西。
procedure CurPageChanged(CurPageID: Integer);
var
  kind, py: String;
begin
  if (CurPageID <> ChoicePage.ID) or InterpSeeded then Exit;
  InterpSeeded := True;

  kind := ReadPointerKey(PointerPath, 'kind');
  py := ReadPointerKey(PointerPath, 'python');
  OldKind := kind;
  OldPython := py;

  if CompareText(kind, 'adopted') = 0 then
  begin
    ChoicePage.SelectedValueIndex := 1;
    if py <> '' then
      PathPage.Values[0] := py;
  end
  else if CompareText(kind, 'bundled') = 0 then
    ChoicePage.SelectedValueIndex := 0;
end;

// 向导当前选择是否**不等于**磁盘旧值 —— 不看控件事件，只看结果，
// 所以键盘、鼠标、静默、脚本跑法都一样算数。
procedure NoteInterpChanged;
begin
  if not InterpSeeded then Exit;            // 没有旧值可保：属首次安装
  if WantBundledPython then
  begin
    if CompareText(OldKind, 'bundled') <> 0 then InterpTouched := True;
  end
  else
  begin
    if CompareText(OldKind, 'adopted') <> 0 then
      InterpTouched := True
    else if CompareText(Trim(PathPage.Values[0]), OldPython) <> 0 then
      InterpTouched := True;
  end;
end;

// 校验用户选的 python.exe：存在 + 能 import cv2/numpy。
// 静默安装（/VERYSILENT）时也会走到这里，默认值=0 不需要校验路径。
function NextButtonClick(CurPageID: Integer): Boolean;
var
  py: String;
  rc: Integer;
begin
  Result := True;
  // 离开解释器相关页面时结算一次"用户到底改了没有"（见 NoteInterpChanged）。
  // 放在这里而不是页面事件里：向导页没有点击事件，而"结果是否不同"比
  // "点没点过"更贴近语义（键盘/鼠标/静默跑法一致）。
  if (CurPageID = ChoicePage.ID) or (CurPageID = PathPage.ID) then
    NoteInterpChanged;

  if CurPageID <> PathPage.ID then Exit;
  if ChoicePage.SelectedValueIndex = 0 then Exit;

  py := Trim(PathPage.Values[0]);
  if (py = '') or not FileExists(py) then
  begin
    if IsChinese then
      MsgBox('请选择有效的 python.exe 路径。', mbError, MB_OK)
    else
      MsgBox('Please select a valid python.exe path.', mbError, MB_OK);
    Result := False;
    Exit;
  end;
  // -c 探针：真跑一次 import，不靠"路径看起来对"。SW_HIDE 避免弹黑框。
  if Exec(py, '-c "import cv2, numpy"', '', SW_HIDE, ewWaitUntilTerminated, rc) then
  begin
    if rc <> 0 then
    begin
      if IsChinese then
        MsgBox('这个 Python 无法 import cv2 和 numpy。' + #13#10 +
               '请换一个解释器，或使用安装包自带的 Python。', mbError, MB_OK)
      else
        MsgBox('This Python cannot import cv2 and numpy.' + #13#10 +
               'Please choose another interpreter, or use the bundled one.', mbError, MB_OK);
      Result := False;
    end;
  end
  else
  begin
    if IsChinese then
      MsgBox('无法运行所选的 Python。请检查路径后重试。', mbError, MB_OK)
    else
      MsgBox('Could not run the selected Python. Check the path and try again.', mbError, MB_OK);
    Result := False;
  end;
end;

// 安装完成时写 config/python_env.txt。
// 格式与 apps/setup_env.py 的 write_pointer() 一致：
//   python=<相对或绝对路径>  kind=...  created=...  python_version=...  verified=...
function PyVer: String;
begin
  if WantBundledPython then Result := '3.14.10' else Result := 'external';
end;

function VerifiedList: String;
begin
  if WantBundledPython then Result := 'cv2,numpy,scipy,tkinter' else Result := 'cv2,numpy';
end;

// 是否该写指针（0.3.4 修：升级不再静默改回 bundled）。
//
//   - 没有旧文件            → 写（首次安装，默认 bundled 合理）；
//   - 有旧文件且没动过向导页 → **不写**（保留用户上次选的 conda / 外部解释器）；
//   - 有旧文件且改过        → 写（用户这次明确要换）。
//
// "动过"由 NoteInterpChanged 结算：它比的是"向导当前选择 vs 磁盘旧值"，
// 而 CurPageChanged 已把向导默认值预选成磁盘旧值 —— 所以一路 Next 必然相等。
function ShouldWritePointer: Boolean;
var
  kind, py: String;
begin
  if not FileExists(PointerPath) then
  begin
    Result := True;                       // 首次安装
    Exit;
  end;

  if InterpTouched then
  begin
    Result := True;                       // 用户明确换了
    Exit;
  end;

  // 兜底再比一次：老版本安装器/手写指针可能缺 kind 行，逐项比。
  kind := ReadPointerKey(PointerPath, 'kind');
  py := ReadPointerKey(PointerPath, 'python');
  if WantBundledPython then
    Result := CompareText(kind, 'bundled') <> 0
  else
    Result := (CompareText(kind, 'adopted') <> 0)
              or (CompareText(py, Trim(PathPage.Values[0])) <> 0);
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  lines: TStringList;
begin
  if CurStep <> ssPostInstall then Exit;

  if WantBundledPython then
  begin
    // 绝对路径：运行时不跟 {app} 走，固定放 C:（见 [Files] 的说明）。
    ChosenPython := ExpandConstant('{localappdata}\SphereMotion\runtime\python\python.exe');
    ChosenKind := 'bundled';
  end
  else
  begin
    ChosenPython := Trim(PathPage.Values[0]);
    ChosenKind := 'adopted';
  end;

  // 覆盖升级：用户没主动改解释器页就保留原文件，别把 conda 静默改回 bundled。
  if not ShouldWritePointer then
  begin
    Log('保留既有 config\python_env.txt（本次向导未改变解释器选择）');
    Exit;
  end;

  lines := TStringList.Create;
  try
    lines.Add('# sphere-python-env v1 - generated by installer; do not edit');
    lines.Add('python=' + ChosenPython);
    lines.Add('kind=' + ChosenKind);
    lines.Add('created=by-installer');
    lines.Add('python_version=' + PyVer);
    lines.Add('verified=' + VerifiedList);
    // 确保 config\ 存在（源码包里有 .gitkeep，已随 [Files] 装好）
    if not DirExists(ExpandConstant('{app}\config')) then
      CreateDir(ExpandConstant('{app}\config'));
    lines.SaveToFile(ExpandConstant('{app}\' + '{#PointerRel}'));
  finally
    lines.Free;
  end;
end;

// ---------------------------------------------------------------------------
// 卸载前自动结束本程序的进程。
//
// 只认安装目录 / 内嵌 runtime 下的进程，不按 python.exe 名字乱杀；helper 在
// installer\stop_app.ps1，uninstall.bat 的兜底路径复用同一份实现。
// 卸载器自身（uninsNNN.exe）和 PowerShell/cmd 父进程由 helper 排除。
// ---------------------------------------------------------------------------
procedure StopAppProcesses;
var
  rc: Integer;
  appDir, runtimeDir, helper: String;
begin
  appDir := ExpandConstant('{app}');
  runtimeDir := ExpandConstant('{localappdata}\SphereMotion\runtime');
  helper := appDir + '\installer\stop_app.ps1';
  if FileExists(helper) then
    Exec('powershell.exe',
      '-NoProfile -ExecutionPolicy Bypass -File "' + helper + '" ' +
      '-AppDir "' + appDir + '" -RuntimeDir "' + runtimeDir + '"',
      '', SW_HIDE, ewWaitUntilTerminated, rc)
  else
    // 旧安装包没有 helper 时的最小兜底；正常安装包不使用这条。
    Exec('taskkill.exe', '/F /T /IM launcher.exe', '',
      SW_HIDE, ewWaitUntilTerminated, rc);
end;

// ---------------------------------------------------------------------------
// 卸载选项：用真正的勾选框选择要删除的内容。
//
// Inno 的卸载器没有安装向导的 CreateCustomPage 生命周期，但可以创建标准
// TSetupForm；这里用 TNewCheckBox 做一页选择框：
//   - 程序文件：Inno 卸载器负责，必删，所以勾选且禁用；
//   - 用户数据：默认不勾，勾了才删 config/data/logs/outputs；
//   - 内嵌运行时：默认勾选，取消勾选则保留 %LOCALAPPDATA%\SphereMotion\runtime。
// 只有点「卸载」才返回 True；点「取消」不杀进程、不删任何东西。
// ---------------------------------------------------------------------------
function ShowUninstallOptions(): Boolean;
var
  Form: TSetupForm;
  Title, Hint: TNewStaticText;
  ProgramCheck, DataCheck, ConfigCheck, LogsCheck, OutputsCheck,
    RuntimeCheck: TNewCheckBox;
  OKButton, CancelButton: TNewButton;
  W: Integer;
begin
  Result := False;
  Form := CreateCustomForm(ScaleX(600), ScaleY(400), False, True);
  try
    Form.Caption := '卸载 · 球形物体三维运动轨迹识别 / Uninstall';

    Title := TNewStaticText.Create(Form);
    Title.Parent := Form;
    Title.Left := ScaleX(16);
    Title.Top := ScaleY(14);
    Title.Width := Form.ClientWidth - ScaleX(32);
    Title.AutoSize := False;
    Title.Font.Style := [fsBold];
    if IsChinese then
      Title.Caption := '选择要卸载的内容'
    else
      Title.Caption := 'Choose what to remove';

    Hint := TNewStaticText.Create(Form);
    Hint.Parent := Form;
    Hint.Left := ScaleX(16);
    Hint.Top := ScaleY(40);
    Hint.Width := Form.ClientWidth - ScaleX(32);
    Hint.Height := ScaleY(30);
    Hint.AutoSize := False;
    Hint.WordWrap := True;
    if IsChinese then
      Hint.Caption := '程序文件由卸载器强制删除；下面每一项都可以单独勾选保留。'
    else
      Hint.Caption := 'Program files are always removed. Each item below can be kept separately.';

    ProgramCheck := TNewCheckBox.Create(Form);
    ProgramCheck.Parent := Form;
    ProgramCheck.Left := ScaleX(16);
    ProgramCheck.Top := ScaleY(80);
    ProgramCheck.Width := Form.ClientWidth - ScaleX(32);
    ProgramCheck.Height := ScaleY(22);
    ProgramCheck.Checked := True;
    ProgramCheck.Enabled := False;
    if IsChinese then
      ProgramCheck.Caption := '程序文件（必删）'
    else
      ProgramCheck.Caption := 'Program files (required)';

    DataCheck := TNewCheckBox.Create(Form);
    DataCheck.Parent := Form;
    DataCheck.Left := ScaleX(16);
    DataCheck.Top := ScaleY(112);
    DataCheck.Width := Form.ClientWidth - ScaleX(32);
    DataCheck.Height := ScaleY(22);
    DataCheck.Checked := False;
    if IsChinese then
      DataCheck.Caption := '删除 data（录制会话）'
    else
      DataCheck.Caption := 'Remove data (recorded sessions)';

    ConfigCheck := TNewCheckBox.Create(Form);
    ConfigCheck.Parent := Form;
    ConfigCheck.Left := ScaleX(16);
    ConfigCheck.Top := ScaleY(140);
    ConfigCheck.Width := Form.ClientWidth - ScaleX(32);
    ConfigCheck.Height := ScaleY(22);
    ConfigCheck.Checked := False;
    if IsChinese then
      ConfigCheck.Caption := '删除 config（装置档案 / 标定）'
    else
      ConfigCheck.Caption := 'Remove config (profiles / calibration)';

    LogsCheck := TNewCheckBox.Create(Form);
    LogsCheck.Parent := Form;
    LogsCheck.Left := ScaleX(16);
    LogsCheck.Top := ScaleY(168);
    LogsCheck.Width := Form.ClientWidth - ScaleX(32);
    LogsCheck.Height := ScaleY(22);
    LogsCheck.Checked := False;
    if IsChinese then
      LogsCheck.Caption := '删除 logs（运行日志）'
    else
      LogsCheck.Caption := 'Remove logs (runtime logs)';

    OutputsCheck := TNewCheckBox.Create(Form);
    OutputsCheck.Parent := Form;
    OutputsCheck.Left := ScaleX(16);
    OutputsCheck.Top := ScaleY(196);
    OutputsCheck.Width := Form.ClientWidth - ScaleX(32);
    OutputsCheck.Height := ScaleY(22);
    OutputsCheck.Checked := False;
    if IsChinese then
      OutputsCheck.Caption := '删除 outputs（导出 / 一次性产物）'
    else
      OutputsCheck.Caption := 'Remove outputs (exports / one-off artifacts)';

    RuntimeCheck := TNewCheckBox.Create(Form);
    RuntimeCheck.Parent := Form;
    RuntimeCheck.Left := ScaleX(16);
    RuntimeCheck.Top := ScaleY(224);
    RuntimeCheck.Width := Form.ClientWidth - ScaleX(32);
    RuntimeCheck.Height := ScaleY(22);
    RuntimeCheck.Checked := True;
    if IsChinese then
      RuntimeCheck.Caption := '删除内嵌 Python 运行时（%LOCALAPPDATA%\SphereMotion\runtime）'
    else
      RuntimeCheck.Caption := 'Remove bundled Python runtime (%LOCALAPPDATA%\SphereMotion\runtime)';

    OKButton := TNewButton.Create(Form);
    OKButton.Parent := Form;
    OKButton.Caption := '卸载 / Uninstall';
    OKButton.ModalResult := mrOk;
    OKButton.Default := True;
    OKButton.Height := ScaleY(23);
    W := ScaleX(110);
    OKButton.Width := W;

    CancelButton := TNewButton.Create(Form);
    CancelButton.Parent := Form;
    CancelButton.Caption := '取消 / Cancel';
    CancelButton.ModalResult := mrCancel;
    CancelButton.Cancel := True;
    CancelButton.Height := ScaleY(23);
    CancelButton.Width := W;
    CancelButton.Left := Form.ClientWidth - ScaleX(16) - W;
    CancelButton.Top := Form.ClientHeight - ScaleY(23 + 12);
    OKButton.Left := CancelButton.Left - ScaleX(8) - W;
    OKButton.Top := CancelButton.Top;

    Form.ActiveControl := OKButton;
    if Form.ShowModal() = mrOk then
    begin
      DeleteData := DataCheck.Checked;
      DeleteConfig := ConfigCheck.Checked;
      DeleteLogs := LogsCheck.Checked;
      DeleteOutputs := OutputsCheck.Checked;
      DeleteRuntime := RuntimeCheck.Checked;
      Result := True;
    end;
  finally
    Form.Free();
  end;
end;

function InitializeUninstall(): Boolean;
begin
  // 静默卸载不弹窗；默认保留全部用户数据，但运行时跟程序一起删。
  if UninstallSilent then
  begin
    DeleteData := False;
    DeleteConfig := False;
    DeleteLogs := False;
    DeleteOutputs := False;
    DeleteRuntime := True;
    StopAppProcesses;
    Result := True;
    Exit;
  end;

  if not ShowUninstallOptions() then
  begin
    Result := False;
    Exit;
  end;

  // 用户点「卸载」后才结束进程；没有额外的“是否强制结束”询问。
  StopAppProcesses;
  Result := True;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
  begin
    if DeleteRuntime then
    begin
      DelTree(ExpandConstant('{app}\runtime'), True, True, True);
      DelTree(ExpandConstant('{localappdata}\SphereMotion\runtime'), True, True, True);
    end;
    if DeleteData then
      DelTree(ExpandConstant('{app}\data'), True, True, True);
    if DeleteConfig then
      DelTree(ExpandConstant('{app}\config'), True, True, True);
    if DeleteLogs then
      DelTree(ExpandConstant('{app}\logs'), True, True, True);
    if DeleteOutputs then
      DelTree(ExpandConstant('{app}\outputs'), True, True, True);
  end;
end;
