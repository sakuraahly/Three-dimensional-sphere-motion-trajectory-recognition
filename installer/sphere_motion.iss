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
;   3. **运行环境只有一种**（2026-12-04 用户裁决）：内嵌 Python 运行时总是
;      随安装包装到 {app}\runtime，安装最后一步总是写
;      config/python_env.txt 指向它（kind=bundled）。向导里不再询问解释器，
;      也不接受本机已有的 python.exe —— 少一个选择就少一类"装完打不开"。
;      指针仍与 setup_env.py 的 write_pointer 同格式，
;      Go launcher / bat / Python 三方同读这一份真相；
;   4. 运行时随 {app} 安装，支持 /DIR 指向隔离测试目录。
; ===========================================================================

#define AppName "球形物体三维运动轨迹识别"
#define AppVer "0.3.5"
; 与 installer/build_runtime.py 的 PY_VERSION 保持一致（两边对不上就是打包错了）。
#define PyVersion "3.14.10"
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
; 安装过程使用固定内嵌运行时，免去解释器选择页。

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
; 内嵌 Python 运行时：**无条件安装**。2026-12-04 起没有"用本机 Python"
; 这条路径，所以这里不能再有 Check: —— 向导里也没有解释器页了。
;
; 运行时随 {app} 放置，/DIR 隔离安装不会污染真实用户目录。
;
; `uninsneveruninstall`（0.3.4 补，别删）：Inno 默认会删掉自己安装过的**全部**
; 文件，那条规则会越过 [Code] 的勾选逻辑，让卸载页的「删除内嵌 Python 运行时」
; 勾了没勾都一样。加了它，安装器不再自动删 runtime，删不删只由
; CurUninstallStepChanged 里的 DelTree(DeleteRuntime) 决定 —— 勾选语义才成立。
Source: "{#StageDir}\runtime\*"; DestDir: "{app}\runtime"; Flags: ignoreversion recursesubdirs createallsubdirs uninsneveruninstall

[Icons]
; 快捷方式图标显式指向应用母版：launcher.exe 可能是上一版编译的（嵌入的是旧标志），
; 不写 IconFilename 就会出现"桌面一个样、窗口另一个样"（2026-11-28 用户报图标没改）。
Name: "{group}\{#AppName}"; Filename: "{app}\launcher.exe"; IconFilename: "{app}\assets\icons\app.ico"; Tasks: startmenu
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
// 安装：内嵌运行时 + 指针文件。向导里没有自定义页。
//
// 2026-12-04 用户裁决：**只装内嵌运行时**。安装路径上不再提供"用本机已有的
// python.exe"这个选择 —— 安装后的开发者模式仍可用「Python 运行环境」
// 走 apps/setup_env.py --adopt 进行维护，而它带来的
// "选错解释器、装完打不开"却发生在最不该出问题的时刻。
//
// 指针协议：与 apps/setup_env.py 的 write_pointer() 同格式，纯文本 key=value。
// 安装那一刻可能连 Python 都没配好，所以不能靠 Python 解析；Go launcher 按
// `python=` 行取值，run.bat 用 for /f 读同一行 —— 三方同读一份真相。
// ---------------------------------------------------------------------------
var
  DeleteData: Boolean;
  DeleteConfig: Boolean;
  DeleteLogs: Boolean;
  DeleteOutputs: Boolean;
  DeleteRuntime: Boolean;

function IsChinese: Boolean;
begin
  Result := ActiveLanguage = 'chinesesimplified';
end;

// 内嵌解释器的绝对路径随 {app}，支持 /DIR 隔离安装。
function BundledPython: String;
begin
  Result := ExpandConstant('{app}\runtime\python\python.exe');
end;

function PointerPath: String;
begin
  Result := ExpandConstant('{app}\' + '{#PointerRel}');
end;

// 安装最后一步：写 config\python_env.txt，**永远**指向内嵌运行时。
//
// 升级也走这里：旧用户如果曾选过外部解释器（kind=adopted），本次升级会改回
// bundled —— 与"内嵌运行时是产品的固定组成部分"一致。config\ 下的**其它**
// 文件不动（装置档案、标定路径都保留）：[InstallDelete] 从不列 config\，
// 这一处也只覆盖 python_env.txt 一个文件。
procedure CurStepChanged(CurStep: TSetupStep);
var
  lines: TStringList;
  arr: TArrayOfString;
  py: String;
  i: Integer;
begin
  if CurStep <> ssPostInstall then Exit;

  py := BundledPython;

  // 运行时缺失 = 这次安装是坏的（payload 不全，或复制被安全软件拦下）。
  // 当前安装器显示错误并记录日志，但不会自动回滚；此项需要安装实测验证。
  if not FileExists(py) then
  begin
    Log('警告：内嵌 Python 运行时不存在：' + py);
    SuppressibleMsgBox(
      '内嵌 Python 运行时没有装好：' + #13#10 + py + #13#10#13#10 +
      '程序仍会安装，但启动时可能找不到解释器。请重跑安装程序；' +
      '若反复如此，看安装日志的 [Files] 段，确认 runtime 是否被安全软件拦下。',
      mbError, MB_OK, IDOK);
  end;

  // 确保 config\ 存在（源码包里有 .gitkeep，正常已随 [Files] 装好）
  if not DirExists(ExpandConstant('{app}\config')) then
    CreateDir(ExpandConstant('{app}\config'));

  lines := TStringList.Create;
  try
    lines.Add('# sphere-python-env v1 - generated by installer; do not edit');
    // 2026-12-16：必须写纯 ASCII 相对路径，并以 UTF-8 无 BOM 写盘。
    // TStringList.SaveToFile 在中文 Windows 上按 ANSI(CP936) 写盘，而 run.bat
    // 与 Go launcher 按 UTF-8 读取 —— 中文用户名/安装路径下 python= 会变乱码，
    // 直接找不到解释器。相对路径（相对安装根目录）+ UTF-8 无 BOM，
    // bat / Go / Python / 中英文路径全部通吃。
    lines.Add('python=runtime/python/python.exe');
    lines.Add('kind=bundled');
    lines.Add('created=by-installer');
    lines.Add('python_version={#PyVersion}');
    lines.Add('verified=cv2,numpy,scipy,tkinter');
    SetArrayLength(arr, 6);
    for i := 0 to 5 do
      arr[i] := lines[i];
    SaveStringsToUTF8FileWithoutBOM(PointerPath, arr, False);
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
  runtimeDir := ExpandConstant('{app}\runtime');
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
//   - 内嵌运行时：默认勾选，取消勾选则保留安装目录下的 runtime。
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
      RuntimeCheck.Caption := '删除内嵌 Python 运行时（安装目录下的 runtime）'
    else
      RuntimeCheck.Caption := 'Remove bundled Python runtime (runtime folder inside install directory)';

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
