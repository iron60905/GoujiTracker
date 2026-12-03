"""统一现代暗色主题配色与扁平控件工具（Catppuccin / Slate Dark 风格）。"""
import ctypes
import tkinter as tk

# ---- 全局暗色调色板（深绿牌桌 + 金边风格，对应新版 2×3 记牌器） ----
BG_APP = "#0b1712"        # 最底层窗口底色
BG_PANEL = "#13251e"      # 主面板牌桌绿底色
BORDER_GOLD = "#b59b5c"   # 主面板金边
BG_TOPBAR = "#183328"     # 顶栏底色
BORDER_TOPBAR = "#355847" # 顶栏底部分割线
BG_REMAIN_BAR = "#0d1b15" # 16 牌型余牌条底色
BORDER_REMAIN = "#2b4a3c" # 余牌条底部分割线

BG_SEAT = "#10211a"       # 玩家卡片底色
BORDER_SEAT = "#4d6b5b"   # 玩家卡片边框
BG_SEAT_HEAD = "#162e24"  # 玩家卡片标题行底色
BORDER_SEAT_HEAD = "#2d4d3e"
BG_LEFT_PILL = "#0c1a14"  # “剩 XX”徽章底色
BORDER_LEFT_PILL = "#284b3c"
FG_LEFT_PILL = "#86efac"  # “剩 XX”徽章文字
FG_SEAT_NAME = "#fde68a"  # 玩家名称暖金
FG_TOTAL_NUM = "#f87171"  # 总牌数珊瑚红

BG_STATUS = "#1f3b2f"     # 状态胶囊底色
BORDER_STATUS = "#2f5e4b"
FG_STATUS = "#a7f3d0"     # 状态胶囊文字
BG_OCCLUDED = "#3f1f28"   # 遮挡警告底色
FG_OCCLUDED = "#fca5a5"   # 遮挡警告文字

# 牌格颜色（未出 / 已出）
CARD_BG = "#f6f7f8"
CARD_BORDER = "#9aa5b1"
CARD_PLAYED_BG = "#ef6f64"
CARD_PLAYED_BORDER = "#c53030"
CARD_BADGE_BG = "#f59e0b"
CARD_BADGE_FG = "#ffffff"

CARD_FG_RED = "#c92a2a"
CARD_FG_BLUE = "#364fc7"
CARD_FG_DARK = "#1e293b"
CARD_PLAYED_FG_RED = "#7f1d1d"
CARD_PLAYED_FG_BLUE = "#1d2d7a"
CARD_PLAYED_FG_DARK = "#111827"

# 剩余条数字颜色
REM_LABEL_FG = "#a7f3d0"
REM_ZERO_FG = "#ef4444"
REM_KEY_FG = "#f87171"
REM_LOW_FG = "#fbbf24"
REM_OK_FG = "#ffffff"

# +1 / -1 按钮色系
BTN_PLUS_BG = "#2f9e44"
BTN_PLUS_HOVER = "#37b24d"
BTN_PLUS_FG = "#ffffff"
BTN_MINUS_BG = "#e6a23c"
BTN_MINUS_HOVER = "#f0b44c"
BTN_MINUS_FG = "#1f1400"

# 停止按钮（琥珀橙）
BTN_STOP_BG = "#d97706"
BTN_STOP_HOVER = "#b45309"
BTN_STOP_FG = "#ffffff"

# 禁用按钮样式
BTN_DISABLED_BG = "#263a31"
BTN_DISABLED_FG = "#6b7f75"

# 重置红按钮
BTN_RESET_BG = "#dc2626"
BTN_RESET_HOVER = "#b91c1c"
BTN_RESET_FG = "#ffffff"

# 兼容旧引用（ui_controls 等）
BG_HEADER = "#1e2433"
BG_ROW_A = "#191e2b"
BG_ROW_B = "#1f2536"
BG_SELF = "#1d2a3a"
BG_REMAIN = "#21263a"
BG_TOTAL = "#1c2233"
BG_GRID = "#262e42"

TEXT_MAIN = "#e6edf7"     # 主文字（亮白灰）
TEXT_SUB = "#8b98b4"      # 次要文字 / 表头
TEXT_DIM = "#3c455c"      # 零值弱化色（让非零数字瞬间跳出）
TEXT_ACCENT = "#60a5fa"   # 高亮数字蓝
TEXT_SELF = "#7dd3fc"     # 己方牌亮青
TEXT_GOLD = "#fbbf24"     # 金色提示（己手牌/总计）

# 关键大牌色标（鹰/大王/小王/2 一眼识别）
KEY_COLORS = {
    "鹰":   "#f59e0b",    # 暖金橙
    "大王": "#f87171",    # 珊瑚红
    "小王": "#38bdf8",    # 冰蓝
    "2":    "#fcd34d",    # 琥珀黄
}

# 断张（剩=0）柔和警示色
DUAN_BG = "#3b1b24"
DUAN_FG = "#fca5a5"
DUAN_DIM = "#7f3b4a"

# 剩余张数偏低时的提示色
LOW_REMAIN_FG = "#fbbf24"
OK_REMAIN_FG = "#e2e8f0"

# 按钮色系
BTN_PRIMARY_BG = "#10b981"      # 翡翠绿主按钮（锁定开局）
BTN_PRIMARY_HOVER = "#059669"
BTN_PRIMARY_FG = "#ffffff"

BTN_SEC_BG = "#252d40"          # 次要操作按钮
BTN_SEC_HOVER = "#313c54"
BTN_SEC_FG = "#dde6f4"

BTN_OK_BG = "#1b3b34"           # 日志-确认
BTN_OK_HOVER = "#235247"
BTN_OK_FG = "#6ee7b7"

BTN_DANGER_BG = "#3f1f28"       # 日志-删除
BTN_DANGER_HOVER = "#592836"
BTN_DANGER_FG = "#fca5a5"

# 日志区色系
LOG_BG = "#131722"
LOG_Z0 = "#161b28"
LOG_Z1 = "#1b2131"
LOG_SEL_BG = "#2563eb"
LOG_SEL_FG = "#ffffff"
LOG_FLAG_FG = "#f87171"
LOG_CLEAR_FG = "#64748b"


def make_button(parent, text, command, font=None,
                bg=BTN_SEC_BG, hover_bg=BTN_SEC_HOVER, fg=BTN_SEC_FG,
                padx=10, pady=5):
    """创建现代扁平按钮（无丑陋系统 3D 边框，带鼠标 hover 反馈与禁用态支持）。"""
    btn = tk.Button(
        parent, text=text, command=command,
        font=font, bg=bg, fg=fg,
        activebackground=hover_bg, activeforeground=fg,
        disabledforeground=BTN_DISABLED_FG,
        relief="flat", bd=0, highlightthickness=0,
        cursor="hand2", padx=padx, pady=pady,
    )
    btn._normal_bg = bg
    btn._hover_bg = hover_bg
    btn._normal_fg = fg

    def _enter(_e):
        try:
            if str(btn.cget("state")) != "disabled":
                btn.configure(bg=btn._hover_bg)
        except Exception:
            pass

    def _leave(_e):
        try:
            if str(btn.cget("state")) != "disabled":
                btn.configure(bg=btn._normal_bg)
        except Exception:
            pass

    btn.bind("<Enter>", _enter)
    btn.bind("<Leave>", _leave)
    return btn


def set_button_enabled(btn, enabled: bool) -> None:
    """切换由 make_button 创建的按钮的启用/禁用状态及对应视觉样式。"""
    if btn is None:
        return
    if enabled:
        btn.configure(
            state="normal",
            bg=getattr(btn, "_normal_bg", BTN_SEC_BG),
            fg=getattr(btn, "_normal_fg", BTN_SEC_FG),
            cursor="hand2",
        )
    else:
        btn.configure(
            state="disabled",
            bg=BTN_DISABLED_BG,
            fg=BTN_DISABLED_FG,
            disabledforeground=BTN_DISABLED_FG,
            cursor="",
        )


def enable_dark_titlebar(win) -> None:
    """在 Windows 10/11 上开启原生深色标题栏，与暗色界面浑然一体。"""
    try:
        win.update_idletasks()
        u = ctypes.windll.user32
        u.GetParent.argtypes = [ctypes.c_void_p]
        u.GetParent.restype = ctypes.c_void_p
        wid = win.winfo_id()
        hwnd = u.GetParent(wid) or wid
        dwm = ctypes.windll.dwmapi
        dwm.DwmSetWindowAttribute.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint
        ]
        val = ctypes.c_int(1)
        # Windows 11 / Win10 20H1+ 用属性 20，旧版 Win10 用属性 19
        for attr in (20, 19):
            res = dwm.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(val), ctypes.sizeof(val))
            if res == 0:
                break
    except Exception:
        pass


def _enable_taskbar_and_minimize(win) -> int:
    """让 overrideredirect(True) 的无边框窗口正常显示在任务栏并支持最小化/还原。"""
    try:
        win.update_idletasks()
        u = ctypes.windll.user32
        hwnd = u.GetParent(win.winfo_id()) or win.winfo_id()
        GWL_STYLE = -16
        GWL_EXSTYLE = -20
        WS_MINIMIZEBOX = 0x00020000
        WS_SYSMENU = 0x00080000
        WS_EX_APPWINDOW = 0x00040000
        WS_EX_TOOLWINDOW = 0x00000080

        style = u.GetWindowLongW(hwnd, GWL_STYLE)
        u.SetWindowLongW(hwnd, GWL_STYLE, style | WS_MINIMIZEBOX | WS_SYSMENU)

        ex_style = u.GetWindowLongW(hwnd, GWL_EXSTYLE)
        ex_style = (ex_style & ~WS_EX_TOOLWINDOW) | WS_EX_APPWINDOW
        u.SetWindowLongW(hwnd, GWL_EXSTYLE, ex_style)

        # 刷新窗口样式使其立即出现在任务栏
        SWP_FLAGS = 0x0001 | 0x0002 | 0x0004 | 0x0020  # NOSIZE | NOMOVE | NOZORDER | FRAMECHANGED
        u.SetWindowPos(hwnd, 0, 0, 0, 0, 0, SWP_FLAGS)
        return int(hwnd)
    except Exception:
        return 0


def build_custom_titlebar(
    win: tk.Misc,
    parent: tk.Misc,
    title: str,
    *,
    on_close,
    minimizable: bool = False,
    show_in_taskbar: bool = False,
    font_size: int = 9,
) -> tk.Frame:
    """为无边框窗口构建精致的纤细深色标题栏（支持拖动、最小化、关闭）。"""
    win.overrideredirect(True)
    hwnd_ref = [0]

    bar = tk.Frame(parent, bg=BG_APP, height=28)
    bar.pack(fill="x", side="top")
    bar.pack_propagate(False)

    # 左侧品牌色点 + 标题文字
    left = tk.Frame(bar, bg=BG_APP)
    left.pack(side="left", fill="y", padx=(10, 0))

    dot = tk.Label(left, text="◆", bg=BG_APP, fg=BORDER_GOLD, font=("Microsoft YaHei UI", 8))
    dot.pack(side="left", padx=(0, 6))

    title_lbl = tk.Label(
        left,
        text=title,
        bg=BG_APP,
        fg="#d8e6df",
        font=("Microsoft YaHei UI", font_size, "bold"),
    )
    title_lbl.pack(side="left")

    # 右侧窗口操作按钮（紧凑精致，带 hover 反馈）
    right = tk.Frame(bar, bg=BG_APP)
    right.pack(side="right", fill="y")

    def _make_win_btn(text: str, cmd, hover_bg: str, hover_fg: str = "#ffffff") -> tk.Label:
        lbl = tk.Label(
            right,
            text=text,
            bg=BG_APP,
            fg="#8fa89b",
            font=("Segoe UI", 9),
            width=4,
            cursor="hand2",
        )
        lbl.bind("<Enter>", lambda _e: lbl.configure(bg=hover_bg, fg=hover_fg))
        lbl.bind("<Leave>", lambda _e: lbl.configure(bg=BG_APP, fg="#8fa89b"))
        lbl.bind("<Button-1>", lambda _e: cmd())
        lbl.pack(side="left", fill="y")
        return lbl

    if minimizable:
        def _do_minimize():
            hwnd = hwnd_ref[0] or _enable_taskbar_and_minimize(win)
            if hwnd:
                hwnd_ref[0] = hwnd
                ctypes.windll.user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE

        _make_win_btn("—", _do_minimize, hover_bg=BG_TOPBAR, hover_fg="#ffffff")

    _make_win_btn("✕", on_close, hover_bg="#c92a2a", hover_fg="#ffffff")

    # 标题栏底部分割线
    tk.Frame(parent, bg=BORDER_TOPBAR, height=1).pack(fill="x", side="top")

    # 拖动移动窗口
    drag = {"x": 0, "y": 0}

    def _start_drag(event):
        drag["x"] = event.x_root - win.winfo_x()
        drag["y"] = event.y_root - win.winfo_y()

    def _on_drag(event):
        nx = event.x_root - drag["x"]
        ny = event.y_root - drag["y"]
        win.geometry(f"+{nx}+{ny}")

    for widget in (bar, left, dot, title_lbl):
        widget.bind("<ButtonPress-1>", _start_drag)
        widget.bind("<B1-Motion>", _on_drag)

    if show_in_taskbar:
        win.after(10, lambda: hwnd_ref.__setitem__(0, _enable_taskbar_and_minimize(win)))

    return bar
