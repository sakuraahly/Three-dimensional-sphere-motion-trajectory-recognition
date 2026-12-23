// 原生 Win32 启动动画窗（仅 Windows）。
//
// ## 为什么需要它
//
// 双击 launcher.exe（无参启动 GUI）时，旧实现先在主线程同步 findPython
// （跑 `run.bat env`、真跑 import cv2,numpy），再后台拉起 `run.bat guiw`
// （复制 SphereMotion.exe、起 Tk、加载模式选择窗）。这几秒里**没有任何窗口**，
// 用户会以为"点了半天没反应"。
//
// 本文件在进入无参路径后**立即**建一个无边框、双缓冲 GDI 的小卡片窗：
//
//   - 纯 user32.dll + gdi32.dll + kernel32.dll，CGO_ENABLED=0、无额外依赖；
//   - 主屏居中、440×230、圆角（SetWindowRgn + CreateRoundRectRgn）；
//   - 内存 DC 双缓冲（CreateCompatibleDC + CreateCompatibleBitmap + BitBlt），
//     WM_ERASEBKGND 直接返回 1，全程不闪烁；
//   - SetTimer ~16ms（约 60fps）驱动：轨道旋转球 + 脉冲光环 + 流动进度条；
//   - 唯一命名事件 `Local\SphereMotionSplashReady_<pid>` 交给子进程，
//     Python 首个窗口显示后 SetEvent，本窗收到后立即关闭、launcher 干净退出。
//
// 注意：Go 会忽略以 `_` 或 `.` 开头的 .go 文件，源码别用下划线开头命名。

//go:build windows

package main

import (
	"math"
	"os"
	"strconv"
	"sync"
	"syscall"
	"time"
	"unsafe"
)

const twoPi = 2 * math.Pi

// --------------------------------------------------------------------------
// Win32 常量
// --------------------------------------------------------------------------
const (
	wsPopup      = 0x80000000
	wsVisible    = 0x10000000
	wsExTopmost  = 0x00000008
	wmPaint      = 0x000F
	wmEraseBkgnd = 0x0014
	wmTimer      = 0x0113
	wmClose      = 0x0010
	wmDestroy    = 0x0002
	wmQuit       = 0x0012
	wmApp        = 0x8000
	wmAppStage   = wmApp + 1 // 自定义：后台 goroutine 切换阶段文案

	smCxScreen = 0
	smCyScreen = 1

	// SRCCOPY 的完整 DWORD 常量：低 16 位是光栅操作索引，写成截断值会让 BitBlt 画不出内容。
	srcCopy     = 0x00CC0020
	transparent = 1
	idcArrow    = 32512
	nullBrush   = 5
	defaultChar = 1
	cwUsed      = 0xFFFFFFFF

	dtLeft       = 0x0010
	dtCenter     = 0x0001
	dtSingleline = 0x0020
	dtVcenter    = 0x0004

	waitInfinite = 0xFFFFFFFF
	waitObject0  = 0

	// 关闭原因
	reasonReady      = 1 // Python 已 SetEvent，GUI 首窗已显示
	reasonNoPython   = 2 // 没找到 Python，需弹安装确认
	reasonLaunchFail = 3 // 子进程启动失败
	reasonTimeout    = 4 // 25 秒安全兜底

	// 阶段 id（经 PostMessage 传，避免在消息里带指针）
	stageDetect = 1
	stageLaunch = 2

	splashW, splashH = 440, 230
	splashRadius     = 18
	timerId          = 1
	timerIntervalMs  = 16
	splashTimeout    = 25 * time.Second
)

// --------------------------------------------------------------------------
// DLL 过程
// --------------------------------------------------------------------------
var (
	gdi32 = syscall.NewLazyDLL("gdi32.dll")

	registerClassExW = user32.NewProc("RegisterClassExW")
	createWindowExW  = user32.NewProc("CreateWindowExW")
	defWindowProcW   = user32.NewProc("DefWindowProcW")
	getMessageW      = user32.NewProc("GetMessageW")
	translateMessage = user32.NewProc("TranslateMessage")
	dispatchMessageW = user32.NewProc("DispatchMessageW")
	postMessageW     = user32.NewProc("PostMessageW")
	postQuitMessage  = user32.NewProc("PostQuitMessage")
	setTimer         = user32.NewProc("SetTimer")
	killTimer        = user32.NewProc("KillTimer")
	destroyWindow    = user32.NewProc("DestroyWindow")
	invalidateRect   = user32.NewProc("InvalidateRect")
	getDC            = user32.NewProc("GetDC")
	releaseDC        = user32.NewProc("ReleaseDC")
	beginPaint       = user32.NewProc("BeginPaint")
	endPaint         = user32.NewProc("EndPaint")
	getSystemMetrics = user32.NewProc("GetSystemMetrics")
	loadCursorW      = user32.NewProc("LoadCursorW")
	setWindowRgn     = user32.NewProc("SetWindowRgn")
	// FillRect / DrawTextW 实际由 user32 导出（不是 gdi32，接错会 panic）。
	fillRect = user32.NewProc("FillRect")
	drawTextW = user32.NewProc("DrawTextW")
	selectClipRgn    = gdi32.NewProc("SelectClipRgn")

	createCompatibleDC      = gdi32.NewProc("CreateCompatibleDC")
	createCompatibleBitmap = gdi32.NewProc("CreateCompatibleBitmap")
	deleteDC               = gdi32.NewProc("DeleteDC")
	deleteObject           = gdi32.NewProc("DeleteObject")
	bitBlt                 = gdi32.NewProc("BitBlt")
	selectObject           = gdi32.NewProc("SelectObject")
	createSolidBrush       = gdi32.NewProc("CreateSolidBrush")
	createRoundRectRgn     = gdi32.NewProc("CreateRoundRectRgn")
	createFontW            = gdi32.NewProc("CreateFontW")
	setTextColor           = gdi32.NewProc("SetTextColor")
	setBkMode              = gdi32.NewProc("SetBkMode")
	ellipse                = gdi32.NewProc("Ellipse")
	roundRect              = gdi32.NewProc("RoundRect")
	createPen              = gdi32.NewProc("CreatePen")
	getStockObject         = gdi32.NewProc("GetStockObject")

	createEventW       = kernel32.NewProc("CreateEventW")
	waitForSingleObject = kernel32.NewProc("WaitForSingleObject")
	closeHandle        = kernel32.NewProc("CloseHandle")
	getModuleHandleW   = kernel32.NewProc("GetModuleHandleW")
)

// --------------------------------------------------------------------------
// Win32 结构体
// --------------------------------------------------------------------------
type (
	winPoint struct {
		x, y int32
	}
	winRect struct {
		left, top, right, bottom int32
	}
	wndClassEx struct {
		cbSize        uint32
		style         uint32
		wndProc       uintptr
		clsExtra      int32
		wndExtra      int32
		instance      uintptr
		icon          uintptr
		cursor        uintptr
		background    uintptr
		menuName      *uint16
		className     *uint16
		iconSm        uintptr
	}
	winMsg struct {
		hwnd     uintptr
		message  uint32
		wParam   uintptr
		lParam   uintptr
		time     uint32
		pt       winPoint
		lPrivate uint32
	}
	paintStruct struct {
		hdc                        uintptr
		fErase                     int32
		rcPaint                    winRect
		fRestore, fIncUpdate       int32
		rgbReserved                [32]byte
	}
)

func rgb(r, g, b uint8) uint32 {
	return uint32(r) | uint32(g)<<8 | uint32(b)<<16
}

// 调色板（暗色科技风）。
var (
	colBase       = rgb(13, 17, 28)
	colHeader     = rgb(17, 23, 37)
	colBorder     = rgb(56, 66, 92)
	colAccent     = rgb(129, 140, 248)
	colAccentDim  = rgb(79, 88, 168)
	colCyan       = rgb(34, 211, 238)
	colInk        = rgb(236, 240, 248)
	colMuted      = rgb(156, 170, 192)
	colTrack      = rgb(40, 48, 66)
	colRing       = rgb(64, 74, 104)
)

// stageText 阶段 id → 中文状态句。
func stageText(id int) string {
	switch id {
	case stageLaunch:
		return "正在启动界面..."
	default:
		return "正在检测运行环境..."
	}
}

// splash 是启动动画窗的全部状态。整个进程至多一个。
type splash struct {
	hwnd    uintptr
	memDC   uintptr
	memBmp  uintptr
	oldBmp  uintptr // memDC 里被 memBmp 顶掉的原始位图（dispose 前必须选回）
	fontT   uintptr
	fontB   uintptr
	started time.Time
	stage   int

	eventHandle uintptr
	eventName   string

	closeOnce sync.Once
	reasonMu  sync.Mutex
	reason    int
	failMsg   string
}

// activeSplash 让窗口过程取回结构体（单例）。
var activeSplash *splash

func (s *splash) setReason(r int, msg string) {
	s.reasonMu.Lock()
	if s.reason == 0 {
		s.reason = r
		s.failMsg = msg
	}
	s.reasonMu.Unlock()
}

// postStage 线程安全地切换阶段（只投递 id，主线程在 WM_APPSTAGE 里写 stage）。
func (s *splash) postStage(id int) {
	postMessageW.Call(s.hwnd, wmAppStage, uintptr(id), 0)
}

// shutdown 幂等关闭窗口；任何线程都可调。
func (s *splash) shutdown() {
	s.closeOnce.Do(func() {
		postMessageW.Call(s.hwnd, wmClose, 0, 0)
	})
}

// --------------------------------------------------------------------------
// GDI 小工具
// --------------------------------------------------------------------------

// fill 用纯色填充一个矩形区域。
func gdiFill(hdc uintptr, r winRect, color uint32) {
	brush, _, _ := createSolidBrush.Call(uintptr(color))
	fillRect.Call(hdc, uintptr(unsafe.Pointer(&r)), brush)
	deleteObject.Call(brush)
}

// gdiDisc 画实心圆。
func gdiDisc(hdc uintptr, cx, cy, rad int, color uint32) {
	brush, _, _ := createSolidBrush.Call(uintptr(color))
	old, _, _ := selectObject.Call(hdc, brush)
	ellipse.Call(hdc, uintptr(cx-rad), uintptr(cy-rad),
		uintptr(cx+rad), uintptr(cy+rad))
	selectObject.Call(hdc, old)
	deleteObject.Call(brush)
}

// gdiStrokeEllipse 用指定画笔描椭圆（不填充）。
func gdiStrokeEllipse(hdc uintptr, x0, y0, x1, y1 int, color uint32, width int) {
	// PS_SOLID = 0
	pen, _, _ := createPen.Call(0, uintptr(width), uintptr(color))
	nb, _, _ := getStockObject.Call(nullBrush)
	oldPen, _, _ := selectObject.Call(hdc, pen)
	oldBrush, _, _ := selectObject.Call(hdc, nb)
	ellipse.Call(hdc, uintptr(x0), uintptr(y0), uintptr(x1), uintptr(y1))
	selectObject.Call(hdc, oldPen)
	selectObject.Call(hdc, oldBrush)
	deleteObject.Call(pen)
}

// drawText 在给定矩形里画文字。
func drawText(hdc uintptr, text string, r winRect, font uintptr, color uint32, format uint32) {
	old, _, _ := selectObject.Call(hdc, font)
	setTextColor.Call(hdc, uintptr(color))
	setBkMode.Call(hdc, transparent)
	ptr, _ := syscall.UTF16PtrFromString(text)
	drawTextW.Call(hdc, uintptr(unsafe.Pointer(ptr)), uintptr(cwUsed),
		uintptr(unsafe.Pointer(&r)), uintptr(format))
	selectObject.Call(hdc, old)
}

// --------------------------------------------------------------------------
// 绘制
// --------------------------------------------------------------------------
func (s *splash) render() {
	hdc := s.memDC
	// 1) 底色 + 顶部稍亮的标题区。
	gdiFill(hdc, winRect{0, 0, splashW, splashH}, colBase)
	gdiFill(hdc, winRect{0, 0, splashW, 66}, colHeader)

	// 2) 圆角描边（窗口区域已裁圆角，这里沿边描一圈）。
	nullb, _, _ := getStockObject.Call(nullBrush)
	pen, _, _ := createPen.Call(0, 1, uintptr(colBorder))
	op, _, _ := selectObject.Call(hdc, pen)
	ob, _, _ := selectObject.Call(hdc, nullb)
	roundRect.Call(hdc, 1, 1, splashW, splashH, splashRadius*2, splashRadius*2)
	selectObject.Call(hdc, op)
	selectObject.Call(hdc, ob)
	deleteObject.Call(pen)

	// 3) 标题（居中）。
	drawText(hdc, appTitle, winRect{0, 20, splashW, 52}, s.fontT, colInk,
		dtCenter|dtSingleline|dtVcenter)

	// 动画时间量。
	elapsed := time.Since(s.started)
	t := float64(elapsed.Milliseconds())
	// 脉冲 0..1
	pulse := 0.5 + 0.5*sinWave(t/520.0)

	// 4) 轨道视觉（中心 92,116）。
	cx, cy := 92, 116
	// 4a) 两圈脉冲光环：半径随脉冲变化，颜色在暗环与强调色之间插值（无 alpha，靠选色）。
	for k, base := 0, 30.0; k < 2; k, base = k+1, base+10 {
		rr := int(base + 7*pulse)
		// 用混色近似透明度：脉冲强时偏强调色。
		col := blendColor(colRing, colAccent, pulse)
		gdiStrokeEllipse(hdc, cx-rr, cy-rr, cx+rr, cy+rr, col, 1)
	}
	// 4b) 倾斜的轨道椭圆。
	gdiStrokeEllipse(hdc, cx-43, cy-18, cx+43, cy+18, colAccentDim, 1)
	// 4c) 中心球体 + 高光。
	gdiDisc(hdc, cx, cy, 13, colAccent)
	gdiDisc(hdc, cx-4, cy-4, 4, colCyan)
	// 4d) 沿轨道旋转的卫星。
	theta := twoPi * t / 2200.0
	sx := int(float64(cx) + 43*sinWave(theta))
	sy := int(float64(cy) + 18*cosWave(theta))
	gdiDisc(hdc, sx, sy, 5, colCyan)

	// 5) 状态文案（轨道右侧，垂直居中）。
	drawText(hdc, stageText(s.stage), winRect{168, 96, 414, 138},
		s.fontB, colMuted, dtLeft|dtSingleline|dtVcenter)

	// 6) 流动进度条（不确定态：高亮段从左流到右，裁剪在轨道内）。
	barTop, barBottom := 183, 193
	trackRgn, _, _ := createRoundRectRgn.Call(30, uintptr(barTop), 410,
		uintptr(barBottom), 10, 10)
	selectClipRgn.Call(hdc, trackRgn)
	// 轨道底。
	gdiFill(hdc, winRect{30, int32(barTop), 410, int32(barBottom)}, colTrack)
	// 流动段：周期 2400ms，从 -130 从容走到 410（elapsed 是纳秒 Duration，必须乘 time.Millisecond）。
	const barCycle = 2400 * time.Millisecond
	phase := float64(elapsed%barCycle) / float64(barCycle)
	segW := 130
	segX := int(-float64(segW) + phase*float64(410+segW))
	brush, _, _ := createSolidBrush.Call(uintptr(colAccent))
	oldbr, _, _ := selectObject.Call(hdc, brush)
	roundRect.Call(hdc, uintptr(segX), uintptr(barTop),
		uintptr(segX+segW), uintptr(barBottom), 10, 10)
	// 前缘亮条。
	selectObject.Call(hdc, oldbr)
	deleteObject.Call(brush)
	leadBrush, _, _ := createSolidBrush.Call(uintptr(colCyan))
	lb, _, _ := selectObject.Call(hdc, leadBrush)
	roundRect.Call(hdc, uintptr(segX+segW-8), uintptr(barTop),
		uintptr(segX+segW), uintptr(barBottom), 10, 10)
	selectObject.Call(hdc, lb)
	deleteObject.Call(leadBrush)
	// 取消裁剪并删区域。
	selectClipRgn.Call(hdc, 0)
	deleteObject.Call(trackRgn)
}

// sinWave / cosWave：math.Sin / math.Cos 的语义化别名。
func sinWave(x float64) float64 { return math.Sin(x) }
func cosWave(x float64) float64 { return math.Cos(x) }

// blendColor 在两色之间按 0..1 线性插值（GDI 无 alpha，用它近似透明度）。
func blendColor(a, b uint32, t float64) uint32 {
	ar, ag, ab := a&0xFF, (a>>8)&0xFF, (a>>16)&0xFF
	br, bg, bb := b&0xFF, (b>>8)&0xFF, (b>>16)&0xFF
	lerp := func(x, y uint32) uint8 {
		return uint8(float64(x) + (float64(y)-float64(x))*t)
	}
	return rgb(lerp(ar, br), lerp(ag, bg), lerp(ab, bb))
}

// --------------------------------------------------------------------------
// 窗口过程
// --------------------------------------------------------------------------
func splashProc(hwnd uintptr, message uint32, wParam, lParam uintptr) uintptr {
	switch message {
	case wmPaint:
		var ps paintStruct
		hdc, _, _ := beginPaint.Call(hwnd, uintptr(unsafe.Pointer(&ps)))
		// 每次重绘都产出真实动态帧：先画进内存 DC，再用 SRCCOPY 拷到屏幕。
		// 判空 + 判 memDC，防止窗口创建早期还没初始化双缓冲时被系统重绘打到。
		if activeSplash != nil && activeSplash.memDC != 0 {
			activeSplash.render()
			bitBlt.Call(hdc, 0, 0, splashW, splashH, activeSplash.memDC, 0, 0, srcCopy)
		}
		endPaint.Call(hwnd, uintptr(unsafe.Pointer(&ps)))
		return 0
	case wmEraseBkgnd:
		return 1 // 全部在 WM_PAINT 自绘，阻止系统擦除造成闪烁
	case wmTimer:
		invalidateRect.Call(hwnd, 0, 0)
		return 0
	case wmAppStage:
		// 只在主 UI 线程写 stage，避免后台 goroutine 与 render() 数据竞争。
		if activeSplash != nil {
			activeSplash.stage = int(wParam)
		}
		invalidateRect.Call(hwnd, 0, 0)
		return 0
	case wmClose:
		destroyWindow.Call(hwnd)
		return 0
	case wmDestroy:
		killTimer.Call(hwnd, timerId)
		postQuitMessage.Call(0)
		return 0
	}
	ret, _, _ := defWindowProcW.Call(hwnd, uintptr(message), wParam, lParam)
	return ret
}

// --------------------------------------------------------------------------
// 创建 / 消息循环 / 后台监听
// --------------------------------------------------------------------------

// newSplash 立即创建并显示启动窗（不做任何重活，保证 <50ms 显现）。
func newSplash() (*splash, error) {
	instance, _, _ := getModuleHandleW.Call(0)
	className, _ := syscall.UTF16PtrFromString("SphereMotionSplash")
	cursor, _, _ := loadCursorW.Call(0, idcArrow)

	wc := wndClassEx{
		cbSize:     uint32(unsafe.Sizeof(wndClassEx{})),
		wndProc:    syscall.NewCallback(splashProc),
		instance:   instance,
		cursor:     cursor,
		className:  className,
	}
	if ret, _, e := registerClassExW.Call(uintptr(unsafe.Pointer(&wc))); ret == 0 {
		return nil, e
	}

	// 唯一命名事件：手动重置、初始未触发。
	pid := strconv.Itoa(os.Getpid())
	eventName := "Local\\SphereMotionSplashReady_" + pid
	namePtr, _ := syscall.UTF16PtrFromString(eventName)
	ev, _, e := createEventW.Call(0, 1, 0,
		uintptr(unsafe.Pointer(namePtr)))
	if ev == 0 {
		return nil, e
	}

	// 主屏居中。
	sw, _, _ := getSystemMetrics.Call(smCxScreen)
	sh, _, _ := getSystemMetrics.Call(smCyScreen)
	x := (int(sw) - splashW) / 2
	y := (int(sh) - splashH) / 2

	s := &splash{
		stage:       stageDetect,
		started:     time.Now(),
		eventHandle: ev,
		eventName:   eventName,
	}
	activeSplash = s

	hwnd, _, e := createWindowExW.Call(
		wsExTopmost,
		uintptr(unsafe.Pointer(className)),
		0, // 无标题文字
		wsPopup|wsVisible,
		uintptr(x), uintptr(y), splashW, splashH,
		0, 0, instance, 0)
	if hwnd == 0 {
		closeHandle.Call(ev)
		return nil, e
	}
	s.hwnd = hwnd

	// 圆角区域：交给系统后区域归系统所有，不再 DeleteObject。
	rgn, _, _ := createRoundRectRgn.Call(0, 0, splashW+1, splashH+1,
		splashRadius*2, splashRadius*2)
	setWindowRgn.Call(hwnd, rgn, 1)

	// 双缓冲：内存 DC + 兼容位图。
	dc, _, _ := getDC.Call(hwnd)
	memDC, _, _ := createCompatibleDC.Call(dc)
	memBmp, _, _ := createCompatibleBitmap.Call(dc, splashW, splashH)
	// 记下 memDC 原来的位图：GDI 规定"仍被 DC 选中的位图不能 DeleteObject"，
	// dispose 必须先把这位图选回去，否则 DeleteObject 静默失败、位图泄漏。
	oldBmp, _, _ := selectObject.Call(memDC, memBmp)
	releaseDC.Call(hwnd, dc)
	s.memDC, s.memBmp, s.oldBmp = memDC, memBmp, oldBmp

	// 字体（微软雅黑，保证中文清晰）。
	face, _ := syscall.UTF16PtrFromString("Microsoft YaHei UI")
	makeFont := func(height int32, weight int32) uintptr {
		f, _, _ := createFontW.Call(
			uintptr(height), 0, 0, 0, uintptr(weight),
			0, 0, 0, defaultChar, 0, 0, 5, 0,
			uintptr(unsafe.Pointer(face)))
		return f
	}
	s.fontT = makeFont(-22, 700)
	s.fontB = makeFont(-15, 400)

	// 约 60fps 定时器。
	setTimer.Call(hwnd, timerId, timerIntervalMs, 0)

	// 先画一帧，避免首拍空白。
	s.render()
	return s, nil
}

// loop 运行主线程消息循环，直到 WM_QUIT。
func (s *splash) loop() {
	var m winMsg
	for {
		ret, _, _ := getMessageW.Call(uintptr(unsafe.Pointer(&m)), 0, 0, 0)
		if ret == 0 { // WM_QUIT
			break
		}
		translateMessage.Call(uintptr(unsafe.Pointer(&m)))
		dispatchMessageW.Call(uintptr(unsafe.Pointer(&m)))
	}
}

// dispose 释放 GDI / 内核对象（窗口已销毁）。
func (s *splash) dispose() {
	if s.fontT != 0 {
		deleteObject.Call(s.fontT)
	}
	if s.fontB != 0 {
		deleteObject.Call(s.fontB)
	}
	// 顺序不能反：位图还在 memDC 里时 DeleteObject 会失败（返回 0），
	// 必须先把原始位图选回去，再删位图，最后删 DC。
	if s.memBmp != 0 {
		if s.memDC != 0 && s.oldBmp != 0 {
			selectObject.Call(s.memDC, s.oldBmp)
			s.oldBmp = 0
		}
		deleteObject.Call(s.memBmp)
	}
	if s.memDC != 0 {
		deleteDC.Call(s.memDC)
	}
	if s.eventHandle != 0 {
		closeHandle.Call(s.eventHandle)
	}
}

// waitReady 后台等命名事件；Python SetEvent 后关窗。
func (s *splash) waitReady() {
	ret, _, _ := waitForSingleObject.Call(s.eventHandle, waitInfinite)
	if ret == waitObject0 {
		s.setReason(reasonReady, "")
		s.shutdown()
	}
}

// watchTimeout 25 秒安全兜底，防止 launcher 永久残留。
func (s *splash) watchTimeout() {
	time.Sleep(splashTimeout)
	s.setReason(reasonTimeout, "")
	s.shutdown()
}

// launchWithSplash 无参 GUI 路径的完整编排（main.go 调用）。
func launchWithSplash(root string) {
	s, err := newSplash()
	if err != nil || s == nil {
		// 启动窗建不出来：退回旧的同步逻辑，绝不能因此启动不了。
		launchGuiPlain(root)
		return
	}
	go guiWorker(root, s)
	go s.waitReady()
	go s.watchTimeout()

	s.loop()
	s.dispose()

	s.reasonMu.Lock()
	reason, msg := s.reason, s.failMsg
	s.reasonMu.Unlock()

	switch reason {
	case reasonNoPython:
		// 先关窗再走旧的 ask/install/launch 交互（不遮挡系统对话框）。
		launchGuiPlain(root)
	case reasonLaunchFail:
		text := msg
		if text == "" {
			text = "子进程启动失败。"
		}
		alert(text)
	default:
		// reasonReady / reasonTimeout：GUI 已在跑（或超时兜底），launcher 直接退出。
	}
}
