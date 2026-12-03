"""界面缩放适配（高 DPI 屏 + 多显示器动态 Per-Monitor DPI 切换）。

背景：Windows 上导入 mss 会将进程设为 Per-Monitor DPI Aware，Tkinter 控件按
物理像素渲染，拖动窗口到不同缩放比例的外接显示器时不会自动位图缩放。

方案：
  1. 启动时优先按游戏窗口所在显示器的真实 DPI 初始化缩放系数（GetDpiForWindow /
     GetDpiForMonitor），回退注册表 AppliedDPI。
  2. 提供 make_font() 创建可动态更新字号的 Tk Font 对象，及 on_scale_change()
     回调（用于同步 Treeview rowheight 等）。
  3. main.py 监听主窗口移动，一旦跨屏进入不同 DPI 显示器，调用 apply_scale()
     实时刷新全部字体与行高，窗口自动重新贴合，彻底解决跨屏缩放异常。
"""
import ctypes
from ctypes import wintypes

_scale = None
_locked_manual = False   # config.ui_scale > 0 时用户手动锁定缩放，不随跨屏改
_fonts = []              # [(tkfont.Font, base_pt), ...]
_callbacks = []          # [fn(scale), ...]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


def get_system_scale() -> float:
    """读主屏系统显示缩放：注册表 AppliedDPI（200% → 192 → 2.0）。"""
    try:
        import winreg
        k = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, r"Control Panel\Desktop\WindowMetrics")
        dpi, _ = winreg.QueryValueEx(k, "AppliedDPI")
        winreg.CloseKey(k)
        if dpi > 0:
            return dpi / 96.0
    except Exception:
        pass
    return 1.0


def get_window_scale(hwnd) -> float:
    """获取指定 Win32 窗口当前所在显示器的真实 DPI 缩放系数（如 1.0 / 1.25 / 1.5 / 2.0）。"""
    if not hwnd:
        return get_system_scale()
    # 1) Windows 10 1607+ 最直接：GetDpiForWindow
    try:
        u = ctypes.windll.user32
        fn = u.GetDpiForWindow
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = ctypes.c_uint
        dpi = int(fn(hwnd))
        if dpi >= 72:
            return dpi / 96.0
    except Exception:
        pass
    # 2) 回退：MonitorFromWindow + shcore.GetDpiForMonitor
    try:
        u = ctypes.windll.user32
        u.MonitorFromWindow.argtypes = [ctypes.c_void_p, wintypes.DWORD]
        u.MonitorFromWindow.restype = ctypes.c_void_p
        hmon = u.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
        if hmon:
            shcore = ctypes.windll.shcore
            shcore.GetDpiForMonitor.argtypes = [
                ctypes.c_void_p, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint),
            ]
            shcore.GetDpiForMonitor.restype = ctypes.c_long
            dx, dy = ctypes.c_uint(0), ctypes.c_uint(0)
            if shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dx), ctypes.byref(dy)) == 0 and dx.value >= 72:
                return dx.value / 96.0
    except Exception:
        pass
    return get_system_scale()


def get_monitor_work_rect(hwnd):
    """获取指定窗口所在显示器的工作区矩形 (x, y, w, h)（支持副屏负坐标/多屏）。"""
    try:
        u = ctypes.windll.user32
        u.MonitorFromWindow.argtypes = [ctypes.c_void_p, wintypes.DWORD]
        u.MonitorFromWindow.restype = ctypes.c_void_p
        u.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MONITORINFO)]
        u.GetMonitorInfoW.restype = wintypes.BOOL
        hmon = u.MonitorFromWindow(hwnd, 2) if hwnd else None
        if hmon:
            mi = _MONITORINFO()
            mi.cbSize = ctypes.sizeof(_MONITORINFO)
            if u.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                rc = mi.rcWork
                return (rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top)
    except Exception:
        pass
    u = ctypes.windll.user32
    return (0, 0, int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1)))


def configure(scale: float, manual: bool = False) -> None:
    """由 main.py 在创建界面之前调用。传 0/None 表示自动按显示器缩放。"""
    global _scale, _locked_manual
    _locked_manual = bool(manual and scale and scale > 0)
    _scale = float(scale) if (scale and scale > 0) else None


def is_manual_scale() -> bool:
    return _locked_manual


def ui_scale() -> float:
    if _scale is None or _scale <= 0:
        return get_system_scale()
    return _scale


def fsize(pt: int) -> int:
    """字号换算：设计点数 → 按缩放放大后的点数。"""
    return max(1, round(pt * ui_scale()))


def sp(px: int) -> int:
    """像素间距换算。"""
    return round(px * ui_scale())


def make_font(root, family: str, base_pt: int, weight: str = "normal"):
    """创建一个随显示器 DPI 自动更新字号的 Tk Font 对象。"""
    import tkinter.font as tkfont
    f = tkfont.Font(root=root, family=family, size=fsize(base_pt), weight=weight)
    _fonts.append((f, base_pt))
    return f


def on_scale_change(callback) -> None:
    """注册缩放系数变化时的回调 fn(new_scale)。"""
    _callbacks.append(callback)


def apply_scale(new_scale: float, force: bool = False) -> bool:
    """动态切换全局缩放系数，批量更新所有已登记字体和回调。返回是否实际发生变化。"""
    global _scale
    if (not force and _locked_manual) or not new_scale or new_scale <= 0:
        return False
    cur = ui_scale()
    if abs(new_scale - cur) < 0.05:
        return False
    _scale = float(new_scale)
    alive = []
    for f, base_pt in _fonts:
        try:
            f.configure(size=fsize(base_pt))
            alive.append((f, base_pt))
        except Exception:
            pass
    _fonts[:] = alive
    for cb in list(_callbacks):
        try:
            cb(_scale)
        except Exception:
            pass
    return True
