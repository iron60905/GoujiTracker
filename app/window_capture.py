"""Windows 后台窗口直抓（DWM PrintWindow，彻底免疫窗口遮挡）。

原理：
  Windows 10/11 的 DWM 为每个非最小化顶层窗口维护独立的离屏 GPU 合成表面。
  调用 user32.PrintWindow(top_hwnd, mem_dc, PW_RENDERFULLCONTENT=0x00000002)
  可直接从该窗口自身的合成表面拷贝像素，完全不受上层遮挡窗口（微信聊天框、
  浏览器、模拟器伴生浮窗、记牌器自身等）的影响。

  对模拟器/手游助手（如 MuMu / 腾讯手游助手 / 雷电）：
  - DWM 合成表面挂在顶层窗口 top_hwnd 上，抓取 top_hwnd 后按 render_hwnd
    相对 top_hwnd 的客户区偏移直接切片，即可得到 0px 误差、零遮挡的纯游戏画面。
  - 若极少数 GPU 渲染器不支持 PrintWindow（连续返回全黑或失败），自动标记该窗口
    不支持并无缝回退到 mss 屏幕抓图。

安全与性能：
  - 全部 user32/gdi32 函数显式声明 64 位安全签名（c_void_p），杜绝句柄截断崩溃。
  - 每线程独立缓存 DIB Section（threading.local），窗口尺寸不变时零重复分配；
    释放前严格先 SelectObject 恢复旧位图，再 DeleteObject，避免 GDI 句柄泄漏。
"""
from __future__ import annotations

import ctypes
import threading
from ctypes import wintypes
from typing import Optional, Tuple

import numpy as np

PW_CLIENTONLY = 0x00000001
PW_RENDERFULLCONTENT = 0x00000002
DIB_RGB_COLORS = 0
BI_RGB = 0


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


_WIN_API_READY = False
_WIN_API_LOCK = threading.Lock()


def _ensure_win_api():
    global _WIN_API_READY
    if _WIN_API_READY:
        return ctypes.windll.user32, ctypes.windll.gdi32
    with _WIN_API_LOCK:
        if _WIN_API_READY:
            return ctypes.windll.user32, ctypes.windll.gdi32
        u = ctypes.windll.user32
        g = ctypes.windll.gdi32

        u.GetDC.argtypes = [ctypes.c_void_p]
        u.GetDC.restype = ctypes.c_void_p
        u.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        u.ReleaseDC.restype = ctypes.c_int
        u.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.RECT)]
        u.GetWindowRect.restype = wintypes.BOOL
        u.GetClientRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.RECT)]
        u.GetClientRect.restype = wintypes.BOOL
        u.ClientToScreen.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.POINT)]
        u.ClientToScreen.restype = wintypes.BOOL
        u.IsIconic.argtypes = [ctypes.c_void_p]
        u.IsIconic.restype = wintypes.BOOL
        u.IsWindow.argtypes = [ctypes.c_void_p]
        u.IsWindow.restype = wintypes.BOOL
        u.PrintWindow.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT]
        u.PrintWindow.restype = wintypes.BOOL

        g.CreateCompatibleDC.argtypes = [ctypes.c_void_p]
        g.CreateCompatibleDC.restype = ctypes.c_void_p
        g.DeleteDC.argtypes = [ctypes.c_void_p]
        g.DeleteDC.restype = wintypes.BOOL
        g.CreateDIBSection.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_BITMAPINFO),
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        g.CreateDIBSection.restype = ctypes.c_void_p
        g.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        g.SelectObject.restype = ctypes.c_void_p
        g.DeleteObject.argtypes = [ctypes.c_void_p]
        g.DeleteObject.restype = wintypes.BOOL

        _WIN_API_READY = True
        return u, g


class _ThreadDIB:
    """单线程复用的内存 DC + DIBSection，避免高频抓屏反复创建/销毁 GDI 位图。"""

    def __init__(self):
        self.mdc = None
        self.hbmp = None
        self.old_bmp = None
        self.bits_ptr = None
        self.w = 0
        self.h = 0

    def ensure(self, u, g, w: int, h: int) -> bool:
        if w <= 0 or h <= 0:
            return False
        if self.mdc and self.hbmp and self.w == w and self.h == h:
            return True
        self.release(g)
        screen_dc = u.GetDC(None)
        if not screen_dc:
            return False
        try:
            mdc = g.CreateCompatibleDC(screen_dc)
            if not mdc:
                return False
            bmi = _BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = w
            bmi.bmiHeader.biHeight = -h  # top-down DIB
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bmi.bmiHeader.biCompression = BI_RGB
            bits = ctypes.c_void_p()
            hbmp = g.CreateDIBSection(
                mdc, ctypes.byref(bmi), DIB_RGB_COLORS, ctypes.byref(bits), None, 0)
            if not hbmp or not bits.value:
                g.DeleteDC(mdc)
                return False
            old_bmp = g.SelectObject(mdc, hbmp)
            self.mdc = mdc
            self.hbmp = hbmp
            self.old_bmp = old_bmp
            self.bits_ptr = bits.value
            self.w = w
            self.h = h
            return True
        finally:
            u.ReleaseDC(None, screen_dc)

    def release(self, g=None):
        if g is None:
            try:
                _, g = _ensure_win_api()
            except Exception:
                return
        if self.mdc and self.old_bmp:
            try:
                g.SelectObject(self.mdc, self.old_bmp)
            except Exception:
                pass
        if self.hbmp:
            try:
                g.DeleteObject(self.hbmp)
            except Exception:
                pass
        if self.mdc:
            try:
                g.DeleteDC(self.mdc)
            except Exception:
                pass
        self.mdc = None
        self.hbmp = None
        self.old_bmp = None
        self.bits_ptr = None
        self.w = 0
        self.h = 0

    def __del__(self):
        self.release()


def _is_blank_frame(bgr: np.ndarray) -> bool:
    """判定抓取帧是否为无效纯黑/纯色空帧。

    部分不支持 PrintWindow 的 Vulkan/DirectX 模拟器渲染器会返回全黑（max<=4），
    或只返回外层 Qt 壳窗的纯灰底色（如 MuMu 的 #303030，mean=48, std<2），
    而外边缘可能仍残留 Qt 标题栏/边框导致整图 std 偏高。
    因此只检测画面中央 60% 核心区：真实游戏桌中央 std 远大于 5，空渲染区 std < 3.0。
    """
    if bgr is None or bgr.size == 0:
        return True
    h, w = bgr.shape[:2]
    y0, y1 = int(h * 0.20), max(int(h * 0.20) + 1, int(h * 0.80))
    x0, x1 = int(w * 0.20), max(int(w * 0.20) + 1, int(w * 0.80))
    core = bgr[y0:y1, x0:x1]
    ch, cw = core.shape[:2]
    step_y = max(1, ch // 24)
    step_x = max(1, cw // 24)
    sample = core[::step_y, ::step_x]
    if int(sample.max()) <= 4:
        return True
    return float(sample.std()) < 3.0


class BackgroundWindowCapturer:
    """基于 PrintWindow(PW_RENDERFULLCONTENT) 的后台无遮挡抓取器。

    自动健康监测：
      - 连续 3 次返回失败/纯黑帧则标记该 top_hwnd 不支持后台直抓，由调用方回退 mss。
      - 窗口句柄变更后自动重置健康状态重新尝试。
    """

    def __init__(self):
        self._local = threading.local()
        self._status = {}  # top_hwnd -> {"ok": bool|None, "bad_streak": int}

    def _dib(self) -> _ThreadDIB:
        d = getattr(self._local, "dib", None)
        if d is None:
            d = _ThreadDIB()
            self._local.dib = d
        return d

    def is_supported(self, top_hwnd: int) -> Optional[bool]:
        """返回 True(已验证可用) / False(已判定不可用) / None(尚未探测)。"""
        st = self._status.get(int(top_hwnd))
        return None if st is None else st["ok"]

    def reset_hwnd(self, top_hwnd: Optional[int] = None) -> None:
        if top_hwnd is None:
            self._status.clear()
        else:
            self._status.pop(int(top_hwnd), None)

    def _mark_bad(self, top_hwnd: int) -> None:
        st = self._status.setdefault(int(top_hwnd), {"ok": None, "bad_streak": 0})
        st["bad_streak"] += 1
        if st["bad_streak"] >= 3:
            st["ok"] = False

    def _mark_ok(self, top_hwnd: int) -> None:
        self._status[int(top_hwnd)] = {"ok": True, "bad_streak": 0}

    def grab_window_client(
        self,
        top_hwnd: int,
        render_hwnd: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        """后台抓取目标窗口的 render_hwnd 客户区 BGR 帧（不受遮挡影响）。

        失败或该窗口不支持后台抓图时返回 None。
        """
        if not top_hwnd:
            return None
        top_hwnd = int(top_hwnd)
        render_hwnd = int(render_hwnd or top_hwnd)
        if self.is_supported(top_hwnd) is False:
            return None

        u, g = _ensure_win_api()
        if not u.IsWindow(top_hwnd) or u.IsIconic(top_hwnd):
            return None

        # 取顶层窗口外框（PrintWindow PW_RENDERFULLCONTENT 渲染整窗）
        tr = wintypes.RECT()
        if not u.GetWindowRect(top_hwnd, ctypes.byref(tr)):
            return None
        tw, th = tr.right - tr.left, tr.bottom - tr.top
        if tw <= 0 or th <= 0 or tw > 8192 or th > 8192:
            return None

        # 取渲染区（render_hwnd 客户区）屏幕矩形
        cr = wintypes.RECT()
        if not u.GetClientRect(render_hwnd, ctypes.byref(cr)):
            return None
        pt = wintypes.POINT(0, 0)
        if not u.ClientToScreen(render_hwnd, ctypes.byref(pt)):
            return None
        rw, rh = cr.right - cr.left, cr.bottom - cr.top
        if rw <= 0 or rh <= 0:
            return None

        # 1) 若存在独立渲染子窗（如 MuMu nemuwin / 雷电 TheRender / 手游助手 AEngine），
        #    先尝试直接对 render_hwnd 抓客户区（跨进程 Vulkan/DX 子窗不会合成到 top_hwnd 上）
        if render_hwnd != top_hwnd:
            dib = self._dib()
            if dib.ensure(u, g, rw, rh):
                ok_ch = u.PrintWindow(render_hwnd, dib.mdc, PW_CLIENTONLY | PW_RENDERFULLCONTENT)
                if ok_ch:
                    arr_ch = np.ctypeslib.as_array(
                        (ctypes.c_ubyte * (rw * rh * 4)).from_address(dib.bits_ptr)
                    ).reshape((rh, rw, 4))
                    bgr_ch = np.ascontiguousarray(arr_ch[:, :, :3])
                    if not _is_blank_frame(bgr_ch):
                        self._mark_ok(top_hwnd)
                        return bgr_ch

        # 2) 对顶层窗口抓完整 DWM 合成表面，再切片出 render_hwnd 客户区
        dib = self._dib()
        if not dib.ensure(u, g, tw, th):
            return None

        ok = u.PrintWindow(top_hwnd, dib.mdc, PW_RENDERFULLCONTENT)
        if not ok:
            self._mark_bad(top_hwnd)
            return None

        # 从共享 DIB 缓冲区读取并裁出 render_hwnd 客户区
        nbytes = tw * th * 4
        arr = np.ctypeslib.as_array(
            (ctypes.c_ubyte * nbytes).from_address(dib.bits_ptr)
        ).reshape((th, tw, 4))

        ox = max(0, pt.x - tr.left)
        oy = max(0, pt.y - tr.top)
        x1 = min(tw, ox + rw)
        y1 = min(th, oy + rh)
        if x1 <= ox or y1 <= oy:
            return None

        # 复制成独立连续 BGR 数组（释放对 DIB 缓冲区的引用）
        bgr = np.ascontiguousarray(arr[oy:y1, ox:x1, :3])
        if _is_blank_frame(bgr):
            self._mark_bad(top_hwnd)
            return None

        self._mark_ok(top_hwnd)
        return bgr
