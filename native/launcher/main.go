// 球形物体三维运动轨迹识别 —— 原生 Windows 启动器（exe）
//
// 为什么需要它（2026-11-05）：`run.bat` 一直是唯一入口，负责挑 Python、
// 装依赖、路由参数；但双击 .bat 会闪一个黑色控制台窗口，也不像"一个程序"。
// 这个 exe 只是薄薄一层壳：
//
//   - 无参数：先确认有 Python，然后运行 run.bat 的 guiw 分支（pythonw，
//     不创建控制台）。launcher.exe 通过 launcher.manifest 请求管理员权限；
//     子进程继承同一提升令牌。相机需要管理员权限，终端窗口不会出现；
//   - 一个都没找到：询问是否自动跑 `run.bat install`，装完接着启动 GUI；
//   - 有参数：原样转给 `run.bat`（参数路由的唯一产地仍在 bat，不复制一份）；
//   - 失败：弹系统消息框，而不是窗口一闪而过、看起来像"点了没反应"；
//   - --dry-run：只探测环境、把结果写到 outputs/launcher_probe.txt，不启动任何东西。
//
// 编译（在 native/launcher/ 下双击 build.bat），或手动：
//
//   windres -i icon.rc -o icon.syso -O coff
//   set CGO_ENABLED=0
//   go build -ldflags="-s -w -H windowsgui" -o ..\..\launcher.exe .
//
// 产物是静态原生 PE，不依赖 Go 运行时或额外 DLL。**但它和 .bat 一样需要本机
// 有装好 OpenCV 的 Python** —— 它不是把整个应用打包进去。要"连 Python 都不用装"
// 的独立 exe，得走 PyInstaller 把解释器与全部依赖一起打，那是另一件事（体积数百 MB）。
//
// 注意：Go 会忽略以 `_` 或 `.` 开头的 .go 文件，源码别用下划线开头命名。

//go:build windows

package main

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"unsafe"
)

const appTitle = "球形物体三维运动轨迹识别"

var (
	user32           = syscall.NewLazyDLL("user32.dll")
	kernel32         = syscall.NewLazyDLL("kernel32.dll")
	messageBoxW      = user32.NewProc("MessageBoxW")
	allocConsole     = kernel32.NewProc("AllocConsole")
	getConsoleWindow = kernel32.NewProc("GetConsoleWindow")
	showWindow       = user32.NewProc("ShowWindow")
)

// alert 用系统消息框报错。-H windowsgui 的程序没有 stdout/stderr，
// 不弹窗的话失败时就是"双击了没反应"（项目里已经踩过这个坑）。
func alert(msg string) {
	title, _ := syscall.UTF16PtrFromString(appTitle)
	text, _ := syscall.UTF16PtrFromString(msg)
	// MB_OK(0) | MB_ICONERROR(0x10) | MB_TOPMOST(0x40000)
	messageBoxW.Call(0, uintptr(unsafe.Pointer(text)),
		uintptr(unsafe.Pointer(title)), 0x40010)
}

// hideWindow 让子进程不弹控制台黑框（CREATE_NO_WINDOW = 0x08000000）。
func hideWindow(c *exec.Cmd) {
	c.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: 0x08000000}
}

// showConsole 给需要用户看见输出的子进程开一个独立控制台
// (CREATE_NEW_CONSOLE = 0x00000010)。本 exe 用 -H windowsgui 编译、自己没有控制台，
// 子进程默认继承不到有效句柄：既看不到 pip 进度，bat 末尾的 pause 也等不到输入。
// 与 hideWindow 对称，只用在「安装 / 带参数命令行」这两类希望用户盯着看的路径。
func showConsole(c *exec.Cmd) {
	c.SysProcAttr = &syscall.SysProcAttr{CreationFlags: 0x00000010}
}

// cleanEnv 返回启动 Python / run.bat 子进程用的干净环境。
//
// 2026-12-16：宿主机上其它 Python 工程 / conda / 旧版环境可能注入
// PYTHONHOME、PYTHONPATH、TCL_LIBRARY、TK_LIBRARY、CONDA_* 等变量；它们会
// 让安装包内嵌的 Python 3.14 / Tk 9.0 去找外部标准库或旧 Tcl，直接表现为
// "没有 tkinter"、import cv2 失败或各种 DLL 错误。这里统一剥掉，再注入项目
// 自己的 UTF-8 / 隔离设置。PYTHONHOME、TCL_LIBRARY、TK_LIBRARY 一律不设
// （省略），让内嵌解释器按自身目录找 tcl9/tk9 与 DLLs。
func cleanEnv(root string, extra ...string) []string {
	orig := os.Environ()
	out := make([]string, 0, len(orig)+len(extra)+6)
	for _, kv := range orig {
		key := kv
		if idx := strings.IndexByte(kv, '='); idx >= 0 {
			key = kv[:idx]
		}
		upper := strings.ToUpper(key)
		if upper == "PYTHONHOME" || upper == "PYTHONPATH" ||
			upper == "TCL_LIBRARY" || upper == "TK_LIBRARY" ||
			upper == "PYTHONSTARTUP" || upper == "VIRTUAL_ENV" ||
			upper == "PYTHONNOUSERSITE" || upper == "PYTHONUTF8" ||
			upper == "PYTHONIOENCODING" || strings.HasPrefix(upper, "CONDA_") {
			continue
		}
		out = append(out, kv)
	}
	out = append(out,
		"PYTHONUTF8=1",
		"PYTHONIOENCODING=utf-8",
		"PYTHONNOUSERSITE=1",
		"PYTHONPATH="+filepath.Join(root, "src")+string(os.PathListSeparator)+root,
		"SPHERE_LAUNCHED_BY=launcher",
	)
	out = append(out, extra...)
	return out
}

// launchRunBat 用 run.bat 的 guiw 分支：
//   cmd（隐藏） -> run.bat guiw -> SphereMotion.exe -> apps/gui_main.py
// launcher 的 manifest 请求管理员权限，子进程继承同一提升令牌；相机需要
// 这个权限。cmd 用 CREATE_NO_WINDOW，pythonw 不创建控制台，所以没有终端窗口。
//
// 必须注入 SPHERE_LAUNCHED_BY=launcher：这条是**主路径**（双击 exe 走的就是它），
// 而 `launch.log` / 相机失败诊断里"从哪个入口进来的"全靠这个标记区分
// （`apps/_gui_app.py` 的 entry 字段）。
// 2026-11-29 审计发现这里漏了：`batCommand()` / `cleanEnv()` 都注了，
// 唯独主路径没注 → 所有从 launcher.exe 起的进程在日志里都记成 `direct`，
// 而那正是这套日志存在的理由。
//
// readyEvent 非空时（启动动画路径）再注入 SM_SPLASH_READY_EVENT，
// 让 Python 首窗显示后 SetEvent 通知 launcher 关动画窗。
//
// 自动化逃生门：父进程设置 SM_NO_ELEVATE=1 时，给 run.bat 追加 --no-elevate，
// 让它跳过自提权（与命令行 --no-elevate 同义）。只用于无 UAC 的冒烟测试，
// 生产双击路径（launcher.exe 已是管理员）从不设置它。
func launchRunBat(root string, readyEvent string) error {
	bat := filepath.Join(root, "run.bat")
	batArgs := []string{"/c", bat, "guiw"}
	if noElevateRequested() {
		batArgs = append(batArgs, "--no-elevate")
	}
	c := exec.Command("cmd", batArgs...)
	c.Dir = root
	var extra []string
	if readyEvent != "" {
		extra = append(extra, "SM_SPLASH_READY_EVENT="+readyEvent)
	}
	c.Env = cleanEnv(root, extra...)
	c.SysProcAttr = &syscall.SysProcAttr{
		HideWindow:    true,
		CreationFlags: 0x08000000, // CREATE_NO_WINDOW
	}
	return c.Start()
}

// noElevateRequested 读自动化逃生门 SM_NO_ELEVATE：为真时让 run.bat 跳过
// 自提权（等价命令行 --no-elevate）。仅用于无 UAC 的自动化冒烟测试，
// 生产双击路径从不设置它。
func noElevateRequested() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("SM_NO_ELEVATE"))) {
	case "1", "true", "yes":
		return true
	default:
		return false
	}
}

// fileExists 不是目录且存在。
func fileExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
}

func rootDir() string {
	exe, err := os.Executable()
	if err != nil {
		wd, _ := os.Getwd()
		return wd
	}
	return filepath.Dir(exe)
}

// pointerPython 读安装器登记的环境指针（config/python_env.txt）。
// 纯文本 key=value 而不是 JSON：此刻可能连 Python 都还没配好，不能靠
// Python 来解析；bat 用 for /f、Go 按行切分、安装器用 partition，三方同读一份。
// 项目内的值写的是相对路径，按 root 还原；仓库外的值本身就是绝对路径。
func pointerPython(root string) string {
	b, err := os.ReadFile(filepath.Join(root, "config", "python_env.txt"))
	if err != nil {
		return ""
	}
	// 去掉 UTF-8 BOM：带 BOM 时首行不是以 "python=" 开头（旧指针 / 别的工具写的），
	// 虽然安装器现在写无 BOM，读入端也应容错。
	text := strings.TrimPrefix(string(b), "\xef\xbb\xbf")
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "python=") {
			continue
		}
		v := strings.TrimSpace(strings.TrimPrefix(line, "python="))
		if v == "" {
			return ""
		}
		if filepath.IsAbs(v) {
			return v
		}
		return filepath.Join(root, filepath.FromSlash(v))
	}
	return ""
}

// bundledPython 返回安装包自带的内嵌解释器（{root}\runtime\python\python.exe）；
// 不存在则返回空串。指针缺失/损坏时作为回退，避免中文路径乱码导致完全找不到 Python。
func bundledPython(root string) string {
	p := filepath.Join(root, "runtime", "python", "python.exe")
	if fileExists(p) {
		return p
	}
	return ""
}

// ask 弹 Yes/No 框，返回是否点了「是」（IDYES = 6）。
func ask(msg string) bool {
	title, _ := syscall.UTF16PtrFromString(appTitle)
	text, _ := syscall.UTF16PtrFromString(msg)
	// MB_YESNO(4) | MB_ICONQUESTION(0x20) | MB_TOPMOST(0x40000)
	ret, _, _ := messageBoxW.Call(0, uintptr(unsafe.Pointer(text)),
		uintptr(unsafe.Pointer(title)), 0x40024)
	return ret == 6
}

// runInstaller 调 bat 的 install 参数。必须显式开新控制台：pip 下载要几分钟，
// 用户得看得见进度；父进程没有控制台时，bat 末尾的 pause 会立刻返回。
func runInstaller(root string) bool {
	bat := filepath.Join(root, "run.bat")
	if _, err := os.Stat(bat); err != nil {
		return false
	}
	c := exec.Command("cmd", "/c", bat, "install")
	c.Dir = root
	c.Env = cleanEnv(root)
	showConsole(c)
	return c.Run() == nil
}

// findPython 问 `run.bat env`「当前该用哪个 Python」，**不再自己探测**。
//
// ## 为什么（2026-12-01，B-244）
//
// 这里原来有一份 `pythonCandidates()` + `probe()`，与 `run.bat` 的候选表
// **各写一遍**，而且已经不一致了：Go 那份有 `ProgramData\anaconda3`、
// bat 那份没有；bat 还多试 `python3`。同一台机器于是可能
// 「exe 说没环境、双击 run.bat 却启动成功」—— 而用户没有任何办法判断该信谁。
//
// 现在唯一的产地是 `run.bat`：它先看安装器登记的指针、再按 conda 位置、
// 最后看 PATH，每个候选都真跑一次 `import cv2, numpy`。
// exe 只读它的结论（`PY=<路径>` 一行），不再重复第二套语义。
//
// 拿不到 `PY=` 就返回空 —— 调用方据此弹"要不要装环境"，
// **不要**在这里再猜一遍（猜错就会去用一个没装 opencv 的解释器）。
func findPython(root string) (string, int) {
	bat := filepath.Join(root, "run.bat")
	if _, err := os.Stat(bat); err != nil {
		return "", 0
	}
	c := exec.Command("cmd", "/c", bat, "env")
	c.Dir = root
	c.Env = cleanEnv(root)
	hideWindow(c)
	out, err := c.Output()
	if err != nil {
		// `exit /b 1` 表示"没找到环境" —— 那是正常分支，不是异常。
		// 但仍是零输出的情况（bat 缺失 / cmd 起不来）也走这里，一并返回空。
		return "", 0
	}
	tried := 0
	for _, line := range strings.Split(string(out), "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "PY=") {
			continue
		}
		tried = 1
		value := strings.TrimSpace(strings.TrimPrefix(line, "PY="))
		if value != "" {
			return value, tried
		}
	}
	return "", tried
}

// findGuiScript 只认**精确路径** apps/gui_main.py。
//
// ## 为什么去掉了 glob 兜底（2026-11-29 审计）
//
// 旧实现找不到 gui_main.py 时会扫 apps/*.py，取**第一个含 "tkinter" 的**。
// 那在 lib 里排第一的可能是 `help_window.py` / `cameras_dialog.py` / `_gui_*.py`
// —— 于是程序"启动了"，但起来的是个孤儿组件，用户看到的是一个空窗口或者
// 一个没有主界面的对话框，而日志里一切正常。
//
// 宁可明确报"找不到图形界面脚本"，也不要猜对一个"看起来像"的文件：
// 后者是**静默起错程序**，比失败难查得多。
func findGuiScript(root string) string {
	exact := filepath.Join(root, "apps/gui_main.py")
	if st, err := os.Stat(exact); err == nil && !st.IsDir() {
		return exact
	}
	return ""
}

// guiPython 优先用安装包生成的 SphereMotion.exe；没有专用副本再退回
// pythonw.exe（无控制台），最后 python.exe。
func guiPython(py string) string {
	if py == "" {
		return ""
	}
	dir := filepath.Dir(py)
	for _, name := range []string{"SphereMotion.exe", "pythonw.exe"} {
		candidate := filepath.Join(dir, name)
		if st, err := os.Stat(candidate); err == nil && !st.IsDir() {
			return candidate
		}
	}
	return py
}

// batCommand 把参数原样交给 run.bat。bat 自己开控制台并 pause，
// 所以这里统一给子进程开新控制台（test / install / check 等都需要看输出）。
func batCommand(root string, args []string) *exec.Cmd {
	c := exec.Command("cmd", append([]string{"/c", filepath.Join(root, "run.bat")}, args...)...)
	c.Dir = root
	// 给子进程留一个可验证的入口标记：launch.log 里能直接区分
	// “launcher 起的”与“直接跑 run.bat 起的”，不再靠猜。
	// cleanEnv 同时清掉外部 Python/Tk 污染并注入 SPHERE_LAUNCHED_BY=launcher。
	c.Env = cleanEnv(root)
	showConsole(c)
	return c
}

func main() {
	// Win32 窗口的消息队列绑定在创建它的线程上；锁住主 goroutine，保证
	// 建窗与消息循环始终在同一线程，避免跨线程后 WM_CLOSE 投递不到。
	runtime.LockOSThread()

	root := rootDir()
	args := os.Args[1:]

	// 自检模式：不启动 GUI、不弹窗，把探测结果写文件（也给控制台版打印）。
	if len(args) == 1 && args[0] == "--dry-run" {
		py, tried := findPython(root)
		lines := []string{
			fmt.Sprintf("root       = %s", root),
			fmt.Sprintf("pointer    = %s", pointerPython(root)),
			fmt.Sprintf("python     = %s (tried %d candidates)", py, tried),
			fmt.Sprintf("guiPython  = %s", guiPython(py)),
			fmt.Sprintf("guiScript  = %s", findGuiScript(root)),
			fmt.Sprintf("batCommand = %s", batCommand(root, []string{"test"}).String()),
		}
		text := strings.Join(lines, "\n") + "\n"
		_ = os.MkdirAll(filepath.Join(root, "outputs"), 0755)
		_ = os.WriteFile(filepath.Join(root, "outputs", "launcher_probe.txt"),
			[]byte(text), 0644)
		fmt.Print(text)
		return
	}

	// 带参数：原样交给 bat。bat 会自己开控制台、自己 pause，
	// 命令行工具（test / standards / check ...）需要看到输出。
	if len(args) > 0 {
		bat := filepath.Join(root, "run.bat")
		if _, err := os.Stat(bat); err != nil {
			alert("找不到 run.bat，无法执行参数：" + strings.Join(args, " "))
			return
		}
		// Run() 对子进程非 0 退出会返回 *ExitError，判 err != nil 即可覆盖。
		// 不能再丢弃错误：install 失败时 exe 静默退出，用户会以为"点了没反应"。
		if err := batCommand(root, args).Run(); err != nil {
			alert("命令执行失败：" + strings.Join(args, " ") + "\n\n" +
				"请看日志 logs\\misc\\ 或手动运行 run.bat " + strings.Join(args, " "))
		}
		return
	}

	// 无参数正常启动 GUI：先显示原生启动动画窗（<50ms 显现），后台 goroutine
	// 探测/启动，再由 Python 首窗 SetEvent 握手关闭动画窗、launcher 干净退出。
	launchWithSplash(root)
}

// launchGuiPlain 不带启动动画的旧版无参 GUI 逻辑。两个用途：
//  1. 启动动画窗建不出来时的退路（绝不能因此启动不了）；
//  2. 动画路径发现没 Python，关窗后在这里走 ask/install/launch 交互。
func launchGuiPlain(root string) {
	py, _ := findPython(root)
	if py == "" {
		if !ask("还没有检测到可用的运行环境。\n\n" +
			"要现在自动安装吗？\n" +
			"安装器会复用现成环境，或建一份项目内的隔离 .venv 并装好依赖；\n" +
			"需要联网，可能要几分钟，进度会在控制台窗口里显示。") {
			return
		}
		if !runInstaller(root) {
			alert("安装器没能正常结束。\n\n" +
				"请手动运行：run.bat install\n" +
				"日志目录：logs\\misc\\")
			return
		}
		py, _ = findPython(root)
		if py == "" {
			alert("安装器跑完了，但仍找不到可用环境。\n\n" +
				"请看日志目录：logs\\misc\\")
			return
		}
	}
	// 不弹终端，但不是 pythonw：隐藏控制台 + python.exe + 原样 run.bat。
	// 用户实测 run.bat 能开相机、launcher 不能，先把这个环境差异消掉。
	if bat := filepath.Join(root, "run.bat"); fileExists(bat) {
		if err := launchRunBat(root, ""); err != nil {
			alert("启动 run.bat 失败：\n" + err.Error())
		}
		return
	}

	script := findGuiScript(root)
	if script == "" {
		alert("在 " + root + " 里找不到图形界面脚本（apps/gui_main.py）。")
		return
	}

	// 没有 run.bat 时的退路也走无控制台 GUI：多上下文实测相机不依赖
	// console；guiPython() 有 pythonw 就用 pythonw。
	c := exec.Command(guiPython(py), script)
	c.Dir = root
	c.Env = cleanEnv(root)
	hideWindow(c)
	if err := c.Start(); err != nil {
		alert("启动图形界面失败：\n" + err.Error())
		return
	}
	// 故意不 Wait：exe 立刻退出，GUI 作为独立进程继续运行。
}

// guiLaunchFailMessage 是直接启动 GUI 后子进程很快异常退出时的提示。
// 放在 guiWorker 外面：避免把 "run.bat" 字样带进指针快路径（静态判据要求
// 快路径不触碰 bat），也让提示集中在一处。
func guiLaunchFailMessage(root string) string {
	return "图形界面启动后异常退出。\n\n" +
		"请查看日志：outputs\\logs\\gui_errors.log\n" +
		"或在命令行运行 run.bat gui 查看完整报错。\n" +
		"安装目录：" + root
}

// guiWorker 在后台 goroutine 里跑环境探测与子进程启动，通过 PostMessage
// 切换动画窗的阶段文案。它**不直接弹窗**：需要交互/报错时先设置原因并关窗，
// 由主线程在窗口销毁后再 ask/alert，保证系统对话框不被启动窗遮挡。
func guiWorker(root string, s *splash) {
	s.postStage(stageDetect)
	// An installer pointer is already the selected interpreter. Start the GUI
	// directly; the legacy batch path probes cv2 twice and patches the icon on
	// every launch, delaying the first window by several seconds.
	{
		py := pointerPython(root)
		if !fileExists(py) {
			py = bundledPython(root)
		}
		if fileExists(py) {
			if script := findGuiScript(root); script != "" {
				c := exec.Command(guiPython(py), script)
				c.Dir = root
				c.Env = cleanEnv(root, "SM_SPLASH_READY_EVENT="+s.eventName)
				hideWindow(c)
				s.postStage(stageLaunch)
				if err := c.Start(); err == nil {
					// 子进程若立刻异常退出（缺 tkinter / DLL 等），不要干等 25 秒
					// 超时才反馈：立即关动画窗并提示错误。退出码 2 = 已有单实例在运行，
					// 只关动画窗、不报错。
					go func() {
						werr := c.Wait()
						if werr == nil {
							return
						}
						var exitErr *exec.ExitError
						if errors.As(werr, &exitErr) && exitErr.ExitCode() == 2 {
							s.shutdown()
							return
						}
						s.setReason(reasonLaunchFail, guiLaunchFailMessage(root))
						s.shutdown()
					}()
					return
				}
			}
		}
	}
	py, _ := findPython(root)
	if py == "" {
		s.setReason(reasonNoPython, "")
		s.shutdown()
		return
	}
	s.postStage(stageLaunch)

	if bat := filepath.Join(root, "run.bat"); fileExists(bat) {
		if err := launchRunBat(root, s.eventName); err != nil {
			s.setReason(reasonLaunchFail, "启动 run.bat 失败：\n"+err.Error())
			s.shutdown()
		}
		// 启动成功：不主动关窗，等 Python SetEvent 或 25s 超时。
		return
	}

	script := findGuiScript(root)
	if script == "" {
		s.setReason(reasonLaunchFail,
			"在 "+root+" 里找不到图形界面脚本（apps/gui_main.py）。")
		s.shutdown()
		return
	}

	// 没有 run.bat 时的退路：无控制台 GUI，并注入事件名。
	c := exec.Command(guiPython(py), script)
	c.Dir = root
	c.Env = cleanEnv(root, "SM_SPLASH_READY_EVENT="+s.eventName)
	hideWindow(c)
	if err := c.Start(); err != nil {
		s.setReason(reasonLaunchFail, "启动图形界面失败：\n"+err.Error())
		s.shutdown()
	}
}
