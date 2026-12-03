"""视觉引擎：截图 + 窗口定位 + ROI 裁剪 + 出牌池差分识别。

- 截图：mss 按窗口客户区区域抓取
- 窗口定位：按 config.window_title_contains 枚举窗口句柄(HWND)，取客户区物理像素矩形
  （GetClientRect + ClientToScreen，与 mss 同一物理坐标空间）；失败回退 screen_origin
- 识别：对每个出牌池 ROI 用模板匹配读全部牌角，与上次读数做差集，得到"新打出的牌"
- 调试：python -m app.vision_engine list   枚举可见窗口标题
        python -m app.vision_engine locate 报告命中的游戏窗口矩形
        python -m app.vision_engine test <截图.png>   静态验证识别效果
"""
import ctypes
import os
import threading
import time
from ctypes import wintypes
from collections import Counter

import cv2
import mss
import numpy as np

from .client_profiles import load_layout_preset, load_profiles, match_client_windows
from .config import CARD_KEYS
from .recognizer import CardRecognizer, glyph_blobs, tight_crop
from .viewport import Viewport, ViewportMapper, detect_content_viewport
from .window_capture import BackgroundWindowCapturer

# 出牌池字形的最低牌面平均亮度：真字形坐在亮牌面上（crop 均值 ~185+），
# 回收/翻面动画里的牌背是暗底亮徽章（均值 ~104）。均值低于此值判为牌背碎片剔除。
POOL_GLYPH_MIN_MEAN = 160.0

# 常规字形路径的整体识别阈值：0.70 可靠滤掉张数UI标签、花色小符号等伪字形。
# 但真 A 角字形在紧邻牌张/轻微位移时会塌到 0.60~0.68（横贯牌面场景实测，
# 0.70 会漏掉 4 个真 A）。这些真 A 全部在顶部牌角带（y<55）且是完整牌角
# （宽≥18、高≥26、亮牌面）；伪字形里同样能塌到 0.6x 的（张数标签/UI 边饰）
# 要么窄（宽≤17），要么短（高24），要么在牌角带之外 → 只对"牌角带完整字形"
# 放宽到 0.58，其余维持 0.70。
POOL_REGULAR_THRESHOLD = 0.70
POOL_CORNER_RELAX_THRESHOLD = 0.58
POOL_CORNER_MAX_Y = 55
POOL_CORNER_MIN_W = 18
POOL_CORNER_MIN_H = 26
# 窄长王列碎片：宽<15 且 高≥40 的块只可能是 大王/小王 竖列（或没拼上的碎片），
# 不是任何普通牌角（A/K/10 等都比这宽）。窄列分槽检测要求跨距>45px，短碎片
# 会漏出到常规路径被误认成数字（实测 43px 王列碎片误认成 4@0.62），这里直接剔除。
POOL_NARROW_TALL_MIN_W = 15
POOL_NARROW_TALL_MIN_H = 40

# 挂王遮挡检测：大王/小王被【挂王】徽章/压牌盖住时，窄列合并触发不了
# （JOK 片段太短 span<45、碎片不足），只剩 JOK 片段可见。
# 用 大王_1.png / 小王_0.png（JOK 片段）灰度裸模板匹配整池，遮挡态 0.93+、
# 完整王卡 0.99，对照另一张王最高 0.67、其他牌 0.6 以下 → 0.80 阈值安全。
# 同 x 簇多尺度命中只计一次，并与窄列检出的王按 x 去重（654 帧双通道都命中）。
POOL_JOK_THRESHOLD = 0.80
POOL_JOK_SCALES = np.linspace(0.55, 1.15, 13)  # 25→13 档：全池 50 次 matchTemplate 是识别主开销

# 普通字形块识别时的候选牌型：排除 大王/小王/鹰（走窄列 + detect_eagles 专用通道，
# 灰度模板匹配对它们只会误报且被过滤掉 → 每次 per-blob 省 5 个模板匹配）
POOL_REGULAR_KEYS = [k for k in CARD_KEYS if k not in ("鹰", "大王", "小王")]


def stroke_blue(crop):
    """大王角标笔画是蓝字(B≫G≈R)，小王是灰字(B≈G≈R)。全片实测：
    大王 B=135~182/G=48~86/R=42~66；小王 B≈G≈R≈63~80；普通牌角文字也是蓝字
    (如 8: B=168/G=43/R=44)，所以颜色只用于在"已确认是王列"的槽里区分大王/小王，
    不能用来凭空发现被盖住的王。
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mask = gray < 150
    if int(mask.sum()) < 20:
        return False
    pix = crop[mask]
    b = float(pix[:, 0].mean())
    g = float(pix[:, 1].mean())
    r = float(pix[:, 2].mean())
    return b > g + 30 and b > r + 30


def merge_h_blobs(blobs, gap=4, max_w=None):
    """把水平相邻的字形块合并成组（'10' 的 '1' 和 '0' 会被拆成两块）。

    按 x 排序后，与已建组"垂直方向有明显重叠且水平间距 <= gap"的块归入同组。
    返回 [(x, y, w, h, n)]，n 为该组合并的原始块数。

    max_w：合并后组宽上限。池子尺度下相邻两张牌的角字形只隔 ~4px，
    但一张牌内的 '10' 字形会重叠；合并后宽度超过 max_w 必为跨了两张牌
    （两张牌并宽 ~49px+，单个 '10' 牌角 ~24px），此时拒绝合并。
    """
    blobs = sorted(blobs, key=lambda b: (b[0], b[1]))
    groups = []  # [x0, y0, x1, y1, n]
    for x, y, w, h, _a in blobs:
        x1, y1 = x + w, y + h
        merged = False
        for g in groups:
            ov = min(y1, g[3]) - max(y, g[1])
            if (ov > 0 and ov >= 0.5 * min(h, g[3] - g[1])
                    and x - g[2] <= gap
                    and (max_w is None or max(x1, g[2]) - min(g[0], x) <= max_w)):
                g[0] = min(g[0], x)
                g[1] = min(g[1], y)
                g[2] = max(g[2], x1)
                g[3] = max(g[3], y1)
                g[4] += 1
                merged = True
                break
        if not merged:
            groups.append([x, y, x1, y1, 1])
    return [(g[0], g[1], g[2] - g[0], g[3] - g[1], g[4]) for g in groups]


def _init_win32_user32():
    """显式声明 64 位安全的 Win32 user32 函数签名，防止 HWND 被截断为 32 位整数。"""
    u = ctypes.windll.user32
    u.IsWindowVisible.argtypes = [ctypes.c_void_p]
    u.IsWindowVisible.restype = wintypes.BOOL
    u.IsIconic.argtypes = [ctypes.c_void_p]
    u.IsIconic.restype = wintypes.BOOL
    u.IsWindow.argtypes = [ctypes.c_void_p]
    u.IsWindow.restype = wintypes.BOOL
    u.GetClassNameW.argtypes = [ctypes.c_void_p, wintypes.LPWSTR, ctypes.c_int]
    u.GetClassNameW.restype = ctypes.c_int
    u.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
    u.GetWindowThreadProcessId.restype = wintypes.DWORD
    u.GetClientRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.RECT)]
    u.GetClientRect.restype = wintypes.BOOL
    u.ClientToScreen.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.POINT)]
    u.ClientToScreen.restype = wintypes.BOOL
    u.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.RECT)]
    u.GetWindowRect.restype = wintypes.BOOL
    return u


_WIN32_USER32 = None


def _user32():
    global _WIN32_USER32
    if _WIN32_USER32 is None:
        _WIN32_USER32 = _init_win32_user32()
    return _WIN32_USER32


def _enum_visible_windows():
    """枚举所有可见且非最小化的顶层窗口，返回 [(hwnd, title, cls), ...]。

    标题/类名读取用 SendMessageTimeoutW（200ms + ABORTIFHUNG）：跨进程窗口
    挂起时 GetWindowText 会阻塞数分钟（2026-08-17 实盘卡死根因），这里
    超时即跳过，绝不长期阻塞调用线程。
    """
    wins = []
    user32 = _user32()
    WM_GETTEXT = 0x000D
    WM_GETTEXTLENGTH = 0x000E
    SMTO_ABORTIFHUNG = 0x0002

    # 显式声明签名：lpdwResult 是 PDWORD_PTR（写入 8 字节 ULONG_PTR），
    # 之前用 4 字节 DWORD 接收导致越界写、内存损坏 → 0xC0000005 崩溃。
    # LPARAM 声明为 c_void_p（ULONG_PTR）：WM_GETTEXT 的 lParam 是接收标题的
    # 缓冲区指针。曾误声明为 c_size_t，导致 ctypes 把 unicode buffer 当整数
    # 转换 → ArgumentError 被 _cb 吞掉 → 所有窗口 title 恒为空 → 游戏窗口
    # 找不到 → 全屏回退 → ROI 整体错位（2026-08-19「对门识别成下联邦」根因）。
    smtw = user32.SendMessageTimeoutW
    smtw.restype = ctypes.c_ssize_t
    smtw.argtypes = [
        ctypes.c_void_p,                     # HWND
        ctypes.c_uint,                       # UINT msg
        ctypes.c_size_t,                     # WPARAM（WM_GETTEXT 的字符数上限，整数）
        ctypes.c_void_p,                     # LPARAM（WM_GETTEXT 的缓冲区指针）
        ctypes.c_uint,                       # UINT fuFlags
        ctypes.c_uint,                       # UINT uTimeout
        ctypes.POINTER(ctypes.c_size_t),     # PDWORD_PTR lpdwResult
    ]

    def _safe_text(hwnd):
        n = ctypes.c_size_t(0)
        smtw(hwnd, WM_GETTEXTLENGTH, 0, 0, SMTO_ABORTIFHUNG, 200,
             ctypes.byref(n))
        size = int(n.value)
        if size <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(size + 1)
        smtw(hwnd, WM_GETTEXT, size + 1, buf, SMTO_ABORTIFHUNG, 200, None)
        return buf.value

    def _cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        try:
            title = _safe_text(hwnd)
        except Exception:
            title = ""   # 读取失败（挂起/异常窗口）按无标题处理，绝不阻塞/崩溃
        cls = ctypes.create_unicode_buffer(256)
        try:
            user32.GetClassNameW(hwnd, cls, 256)
        except Exception:
            pass
        wins.append((hwnd, title, cls.value))
        return True

    EnumWindowsProc = ctypes.WINFUNCTYPE(
        ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    user32.EnumWindows(EnumWindowsProc(_cb), 0)
    return wins


def _window_pid(hwnd):
    pid = wintypes.DWORD()
    ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value


def imread_unicode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def mss_to_bgr(shot):
    """mss 截图是 BGRA；转成 OpenCV 约定的 BGR。

    不能用 RGBA2BGR，否则红蓝通道会互换，训练素材里的红色会变成蓝色。
    """
    return cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)


def roi_has_red(bgr, min_px=40):
    """区域是否含红色像素（鹰章红章/红心红方块牌面）。

    YOLO 鹰模型门控与数据集鹰负样本挑选共用：绝大多数池子无红 → 跳过鹰模型
    （~1-2ms），不拖累推理。红色在 HSV 中绕 0 度折叠，需双区间。
    """
    if bgr is None or bgr.size == 0:
        return False
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    m1 = (h < 10) & (s > 60) & (v > 70)
    m2 = (h > 170) & (s > 60) & (v > 70)
    return int(m1.sum() + m2.sum()) >= min_px


class VisionEngine:
    def __init__(self, config, recognizer=None):
        self.config = config
        self.recognizer = recognizer or CardRecognizer()
        # 每线程独立 mss 实例：GDI 设备上下文非线程安全，跨线程共用同一实例
        # 会间歇性 0xC0000005 崩溃（2026-08-17 实盘空闲崩溃根因之一）。
        self._sct_local = threading.local()
        self.sct = None   # 兼容旧引用（主线程懒加载后可用）
        self._capture_mode = (config.data.get("capture_mode", "auto") or "auto").strip().lower()
        self._bg_capturer = BackgroundWindowCapturer()
        self._bg_logged_hwnd = {}  # top_hwnd -> "bg" | "mss"
        self.window_origin = None
        self.last_pool = {}       # label -> Counter（上一次完整读数）
        self.pool_baseline = {}   # label -> Counter（已计入的牌）
        # 去抖差分状态（消除动画中间帧的分裂读数）
        self._stable_pool = {}    # label -> Counter（当前正在稳定的读数）
        self._stable_hits = {}    # label -> int（连续稳定次数）
        rg = config.data.get("rule_engine", {}) or {}
        self.stable_polls = int(rg.get("stable_polls", 2))
        # 池子识别器：auto 优先极速原生灰度模板 FastPoolRecognizer（~2ms/池，
        # 零 ONNX/YOLO 依赖），不可用时回退 PoolYoloRecognizer，再回退旧模板。
        # 可通过 config.pool_recognizer = "fast" | "yolo" | "template" | "auto" 指定。
        self._pool_yolo = None
        pr_mode = (config.data.get("pool_recognizer", "auto") or "auto").lower()
        if pr_mode in ("auto", "fast"):
            try:
                from .pool_fast import FastPoolRecognizer
                fp = FastPoolRecognizer(config)
                if fp.available:
                    self._pool_yolo = fp
                    print(f"[视觉] 池子识别：{fp.describe()}")
            except Exception as e:
                print(f"[视觉] 极速识别器初始化失败: {e}")
        if self._pool_yolo is None and pr_mode in ("auto", "yolo"):
            try:
                from .pool_yolo import PoolYoloRecognizer
                pr = PoolYoloRecognizer(config, recognizer=self.recognizer)
                if pr.available:
                    self._pool_yolo = pr
                    print(f"[视觉] 池子识别：{pr.describe()}")
            except Exception as e:
                print(f"[视觉] YOLO 识别器初始化失败: {e}")
        self._profiles = load_profiles()
        self.active_client = None
        self._active_layout = "pc_wechat"
        # 保存原始 config.json 的布局快照，切换客户端布局时可无损切回（不改写磁盘 config.json）
        self._base_layout_snapshot = {
            "roi": {
                "hand_region_self": dict((config.data.get("roi") or {}).get("hand_region_self") or {}),
                "played_pools": {
                    k: (dict(v) if isinstance(v, dict) else v)
                    for k, v in ((config.data.get("roi") or {}).get("played_pools") or {}).items()
                },
            },
            "roi_reference_size": dict(config.data.get("roi_reference_size") or {}),
            "roi_reference_viewport": dict(config.data.get("roi_reference_viewport") or {}),
            "phase_center_roi": dict((config.data.get("phase_detector") or {}).get("center_roi") or {}),
            "transfer_tracker": {
                k: v for k, v in (config.data.get("transfer_tracker") or {}).items()
                if k in ("ref_size", "ref_viewport", "card_size", "hand_top_y", "seats")
            },
        }
        self._win_cache = {
            "hwnd": None, "render_hwnd": None, "rect": None,
            "ts": 0.0, "profile_id": None,
        }  # 窗口枚举缓存
        self._vp_cache = {}  # (win_w, win_h) -> (Viewport, ts)（内容视口缓存，剥离标题栏/黑边）
        self._viewport_mapper = self._build_viewport_mapper()
        # 区域缩略图缓存：同一区域像素不变 → 识别结果必相同，直接复用
        # （回放时绝大多数帧是静态的，靠这个把全片回放从分钟级压到秒级）
        self._read_cache = {}  # ("pool", label) / ("hand",) -> (thumb, Counter)
        self._pool_cache_tol = float(config.data.get("pool_cache_tol", 4.0))
        # 先用缩略图判断池子画面是否稳定，再运行 YOLO。这个门放在
        # 模型前面，避免落牌/收牌动画每一帧都触发推理。
        self._pool_visual_stable_polls = max(
            1, int(config.data.get("pool_visual_stable_polls", 2)))
        self._pool_max_infers_per_poll = max(
            0, int(config.data.get("pool_max_infers_per_poll", 1)))
        self._pool_pending = {}  # label -> (latest_thumb, consecutive_hits)
        self._pool_debug = bool(config.data.get("pool_debug", False))
        # 流式调度（抓取/识别解耦）启用时不打旧调度说明，避免误导
        if self._pool_visual_stable_polls > 1 and not (
                config.data.get("pool_stream") or {}).get("enabled", True):
            budget = (str(self._pool_max_infers_per_poll)
                      if self._pool_max_infers_per_poll else "不限")
            print(f"[视觉] 池子调度：5 池轻量变化监测，稳定 "
                  f"{self._pool_visual_stable_polls} 帧后推理，每轮最多 {budget} 池")

    def _region_thumb(self, bgr):
        """区域缩略图：缩小到 64×16 灰度，用于判定区域是否基本未变。

        回放视频有损压缩会让相同源帧解码有 ~0.26 灰度噪声；真变化（出牌/手牌
        少一张）缩略图均值差 23+，容差 2.0 可安全区分。
        """
        if bgr is None or bgr.size == 0:
            return None
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (64, 16), interpolation=cv2.INTER_AREA)

    def _thumb_same(self, a, b, tol=2.0):
        if a is None or b is None or a.shape != b.shape:
            return False
        return float(cv2.absdiff(a, b).astype(np.float32).mean()) <= tol

    # ---------- 截图与窗口定位 ----------
    def _sct(self):
        """每线程独立的 mss 实例（GDI 设备上下文非线程安全）。"""
        s = getattr(self._sct_local, "sct", None)
        if s is None:
            s = mss.MSS()
            self._sct_local.sct = s
            if self.sct is None:
                self.sct = s
        return s

    def grab_screen(self):
        s = self._sct()
        shot = s.grab(s.monitors[0])
        return mss_to_bgr(shot)

    def find_game_window_match(self):
        """按多客户端 Profile 自动查找游戏窗口与渲染子窗口，返回 ClientWindowMatch 或 None。"""
        selected = (self.config.data.get("client_profile", "auto") or "auto").strip()
        kw = (self.config.data.get("window_title_contains", "") or "").strip()
        cls_kw = (self.config.data.get("window_class_contains", "") or "").strip()
        visible = _enum_visible_windows()
        matches = match_client_windows(
            visible,
            self._profiles,
            selected_id=selected,
            self_pid=os.getpid(),
            pid_fn=_window_pid,
            rect_fn=self.window_client_rect,
            legacy_title_kw=kw,
            legacy_class_kw=cls_kw,
        )
        if not matches:
            now = time.time()
            if now - getattr(self, "_last_nomatch_log", 0.0) > 30.0:
                self._last_nomatch_log = now
                vis_titles = [(t, c) for _, t, c in visible if t.strip()]
                print(f"[窗口] 未找到匹配的游戏客户端（profile={selected!r}）。可见窗口："
                      + ("；".join(f"{t!r}({c})" for t, c in vis_titles[:8])
                         or "（无）"))
            return None
        return matches[0]

    def find_game_window(self):
        """查找游戏顶层窗口句柄（兼容旧接口）；同时更新 active_client。"""
        m = self.find_game_window_match()
        if m is None:
            return None
        self.active_client = m
        return m.top_hwnd

    def window_client_rect(self, hwnd):
        """窗口客户区在屏幕上的物理像素矩形 (x, y, w, h)。

        本进程坐标与 mss 截图同属物理像素空间（已验证：GetWindowRect==winfo，
        采样命中），无需 DPI 换算。ROI 是窗口相对坐标，映射到客户区正好。
        """
        user32 = ctypes.windll.user32
        r = wintypes.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(r))
        p = wintypes.POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(p))
        return (p.x, p.y, r.right - r.left, r.bottom - r.top)

    def window_screen_rect(self, hwnd):
        """窗口整体（含边框标题栏）在屏幕上的矩形 (x, y, w, h)。

        供记牌器自身停靠定位：避免顶窗口盖住游戏画面。
        """
        user32 = ctypes.windll.user32
        r = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(r))
        return (r.left, r.top, r.right - r.left, r.bottom - r.top)

    def _hwnd_alive(self, hwnd):
        """窗口句柄是否仍有效（IsWindow 是本地调用，不跨进程发消息，不会超时）。"""
        try:
            return bool(ctypes.windll.user32.IsWindow(hwnd))
        except Exception:
            return False

    def apply_client_layout(self, layout_name: str) -> None:
        """按客户端类型切换内存中的 ROI/视口布局（pc_wechat / android_app），不改写 config.json。"""
        target = (layout_name or "pc_wechat").strip()
        if target == self._active_layout:
            return
        preset = None if target == "pc_wechat" else load_layout_preset(target)
        if preset is None:
            # 恢复原始 config.json 布局
            snap = self._base_layout_snapshot
            roi_cfg = self.config.data.setdefault("roi", {})
            roi_cfg["hand_region_self"] = dict(snap["roi"]["hand_region_self"])
            roi_cfg["played_pools"] = {
                k: (dict(v) if isinstance(v, dict) else v)
                for k, v in snap["roi"]["played_pools"].items()
            }
            self.config.data["roi_reference_size"] = dict(snap["roi_reference_size"])
            self.config.data["roi_reference_viewport"] = dict(snap["roi_reference_viewport"])
            pd = self.config.data.setdefault("phase_detector", {})
            pd["center_roi"] = dict(snap["phase_center_roi"])
            tt = self.config.data.setdefault("transfer_tracker", {})
            tt.pop("ref_viewport", None)
            tt.update(snap.get("transfer_tracker") or {})
            self._active_layout = "pc_wechat"
        else:
            roi_cfg = self.config.data.setdefault("roi", {})
            if preset.get("roi", {}).get("hand_region_self"):
                roi_cfg["hand_region_self"] = dict(preset["roi"]["hand_region_self"])
            if preset.get("roi", {}).get("played_pools"):
                roi_cfg["played_pools"] = {
                    k: (dict(v) if isinstance(v, dict) else v)
                    for k, v in preset["roi"]["played_pools"].items()
                }
            if preset.get("roi_reference_size"):
                self.config.data["roi_reference_size"] = dict(preset["roi_reference_size"])
            if preset.get("roi_reference_viewport"):
                self.config.data["roi_reference_viewport"] = dict(preset["roi_reference_viewport"])
            if preset.get("phase_detector", {}).get("center_roi"):
                pd = self.config.data.setdefault("phase_detector", {})
                pd["center_roi"] = dict(preset["phase_detector"]["center_roi"])
            if preset.get("transfer_tracker"):
                tt = self.config.data.setdefault("transfer_tracker", {})
                tt.update(preset["transfer_tracker"])
            self._active_layout = target
            print(f"[客户端] 已切换布局预设: {preset.get('name', target)}")
        self._viewport_mapper = self._build_viewport_mapper()
        self._vp_cache.clear()
        self._read_cache.clear()
        if self._pool_yolo is not None and hasattr(self._pool_yolo, "_load_ref_sizes"):
            self._pool_yolo._load_ref_sizes()

    def refresh_window_cache(self, force=False):
        """枚举游戏窗口与渲染子窗口并缓存渲染区矩形（TTL 2s）。

        必须在锁外调用（防挂起窗口阻塞枚举导致主线程等锁卡 UI）。
        对模拟器/腾讯手游助手：
          - cache["hwnd"] 保存顶层窗口（用于遮挡检测与主窗口停靠）
          - cache["render_hwnd"] 保存内部画面渲染子窗口（用于 0px 误差精准抓取，自动避开右侧工具栏）
          - cache["rect"] 始终为 render_hwnd 的客户区矩形。
        """
        now = time.time()
        cache = self._win_cache
        if (not force and cache["rect"] is not None
                and now - cache["ts"] < 2.0):
            return cache["rect"]
        # 优先复用已缓存的顶层与渲染句柄（GetClientRect 本地调用，不跨进程发消息）
        top_hwnd = cache.get("hwnd")
        render_hwnd = cache.get("render_hwnd") or top_hwnd
        if (not force and top_hwnd and render_hwnd
                and self._hwnd_alive(top_hwnd) and self._hwnd_alive(render_hwnd)):
            try:
                rect = self.window_client_rect(render_hwnd)
                if rect[2] > 0 and rect[3] > 0:
                    cache["rect"] = rect
                    cache["ts"] = now
                    return rect
            except Exception:
                pass
        match = self.find_game_window_match()
        rect = None
        if match is not None:
            self.active_client = match
            try:
                rect = self.window_client_rect(match.render_hwnd)
            except Exception:
                rect = None
            prev_pid = cache.get("profile_id")
            if prev_pid != match.profile.id and rect and rect[2] > 0 and rect[3] > 0:
                child_note = (
                    f" [渲染子窗 {match.render_cls}]"
                    if match.render_hwnd != match.top_hwnd else ""
                )
                print(f"[客户端] 已匹配 {match.profile.name} ({match.profile.id})"
                      f"{child_note} 画面区 {rect[2]}x{rect[3]}")
                self._vp_cache.clear()
            self.apply_client_layout(match.profile.layout)
            cache["hwnd"] = match.top_hwnd
            cache["render_hwnd"] = match.render_hwnd
            cache["profile_id"] = match.profile.id
        else:
            cache["hwnd"] = None
            cache["render_hwnd"] = None
            cache["profile_id"] = None
        cache["rect"] = rect
        cache["ts"] = now
        return rect

    def cached_window_rect(self):
        return self._win_cache["rect"]

    def using_background_capture(self) -> bool:
        """当前游戏窗口是否处于后台无遮挡直抓模式（DWM PrintWindow）。"""
        if self._capture_mode == "mss":
            return False
        top_hwnd = self._win_cache.get("hwnd")
        if not top_hwnd:
            return False
        st = self._bg_capturer.is_supported(top_hwnd)
        if self._capture_mode == "printwindow":
            return st is not False
        # auto 模式下尚未探测时（None）也先视作后台模式，避免首次抓取前误报遮挡
        return st is not False

    def _grab_window_bg(self):
        """尝试用 DWM PrintWindow 后台直抓当前游戏窗口渲染区（不受任何遮挡窗口影响）。"""
        if self._capture_mode == "mss":
            return None
        top_hwnd = self._win_cache.get("hwnd")
        render_hwnd = self._win_cache.get("render_hwnd") or top_hwnd
        if not top_hwnd:
            return None
        frame = self._bg_capturer.grab_window_client(top_hwnd, render_hwnd)
        if frame is not None and frame.size > 0:
            if self._bg_logged_hwnd.get(top_hwnd) != "bg":
                self._bg_logged_hwnd[top_hwnd] = "bg"
                print("[抓屏] 已启用后台窗口直抓（DWM PrintWindow，彻底免疫窗口遮挡）")
            return frame
        if (self._bg_capturer.is_supported(top_hwnd) is False
                and self._bg_logged_hwnd.get(top_hwnd) != "mss"):
            self._bg_logged_hwnd[top_hwnd] = "mss"
            print("[抓屏] 当前窗口渲染器不支持后台直抓，自动回退屏幕抓图（mss）")
        return None

    def window_occluded(self, cover_ratio=0.15):
        """检测游戏窗口是否被其他窗口遮挡。

        后台直抓模式（DWM PrintWindow）下直接读取目标窗口离屏表面，彻底不受
        上层窗口遮挡影响，直接返回 (False, [])。
        仅在回退到 mss 屏幕抓图模式时才做 z-order 遮挡检测，同时排除同标题/
        同模拟器家族的多进程伴生窗口（如 MuMu 12 的 MuMu安卓设备-1 壳窗）。
        """
        if self.using_background_capture():
            return False, []
        hwnd = self._win_cache.get("hwnd")
        if not hwnd or not self._hwnd_alive(hwnd):
            return False, []
        try:
            gx, gy, gw, gh = self.window_client_rect(hwnd)
        except Exception:
            return False, []
        if gw <= 0 or gh <= 0:
            return False, []
        self_pid = os.getpid()
        try:
            game_pid = _window_pid(hwnd)
        except Exception:
            game_pid = None
        # 同客户端伴生窗口白名单（解决 MuMu/雷电等多进程架构误报自己遮挡自己）
        game_title_l = ""
        emu_brand_kws = []
        if self.active_client is not None:
            game_title_l = (self.active_client.title or "").strip().lower()
            if self.active_client.profile.use_render_child:
                emu_brand_kws = [
                    k.lower() for k in self.active_client.profile.title_keywords
                    if k and k != "多乐够级"
                ]
        game_area = gw * gh
        coverers = []
        seen_game = False
        for w, title, _cls in _enum_visible_windows():
            if w == hwnd:
                seen_game = True
                break   # 之后的窗口都在游戏窗口之下，不遮挡
            if not title.strip():
                continue   # 忽略无标题系统透明层/输入法/浮窗（防误触发遮挡暂停）
            tl = title.strip().lower()
            if game_title_l and tl == game_title_l:
                continue   # 排除多进程模拟器同标题壳窗/叠加层（如 MuMu安卓设备-1）
            if emu_brand_kws and any(k in tl for k in emu_brand_kws):
                continue   # 排除同一模拟器的伴生浮窗/工具层
            try:
                wpid = _window_pid(w)
                if wpid == self_pid or (game_pid and wpid == game_pid):
                    continue   # 排除记牌器自身及游戏同进程伴生浮窗
            except Exception:
                pass
            try:
                r = wintypes.RECT()
                ctypes.windll.user32.GetWindowRect(w, ctypes.byref(r))
                wx, wy = r.left, r.top
                ww, wh = r.right - r.left, r.bottom - r.top
            except Exception:
                continue
            if ww <= 0 or wh <= 0:
                continue
            ox = max(0, min(gx + gw, wx + ww) - max(gx, wx))
            oy = max(0, min(gy + gh, wy + wh) - max(gy, wy))
            if ox <= 0 or oy <= 0:
                continue
            if ox * oy >= game_area * cover_ratio:
                coverers.append(title.strip())
        if not seen_game:
            # 游戏窗口不在可见列表（最小化等）→ 视为不可抓，不算“被遮挡”，
            # 交给 refresh_window_cache 让 rect 置空处理。
            return False, []
        return bool(coverers), coverers

    def grab_pool_roi(self, label):
        """重抓单个出牌池 ROI（标红自动复核用；调用方持锁）。窗口缺失返回 None。"""
        pools = self.config.data.get("roi", {}).get("played_pools") or {}
        roi = pools.get(label)
        if not roi:
            return None
        bg = self._grab_window_bg()
        if bg is not None and bg.size > 0:
            img = self.crop_roi(bg, 0, 0, roi, key=label)
            if img is not None and img.size:
                return img
        rect = self._win_cache["rect"]
        if rect:
            try:
                cx, cy, w, h = rect
                if w > 0 and h > 0:
                    vp = self.get_viewport_for_size(w, h, probe_live=True)
                    r = self._scale_roi_for_size(roi, w, h, key=label, vp=vp)
                    r = self._clip_roi_for_size(r, w, h)
                    if r["w"] and r["h"]:
                        img = self.grab_region(
                            (cx + r["x"], cy + r["y"], r["w"], r["h"]))
                        if img is not None and img.size:
                            return img
            except Exception:
                pass
        return None

    def locate_window(self):
        """兼容入口：优先渲染子窗口句柄，失败回退 screen_origin。"""
        m = self.find_game_window_match()
        if m is not None:
            self.active_client = m
            try:
                x, y, _w, _h = self.window_client_rect(m.render_hwnd)
                self.window_origin = (x, y)
                return self.window_origin
            except Exception:
                pass
        o = self.config.data.get("screen_origin", {"x": 0, "y": 0})
        self.window_origin = (o.get("x", 0), o.get("y", 0))
        return self.window_origin

    def grab_region(self, rect):
        """按屏幕物理矩形 (x, y, w, h) 抓取 BGR 帧（支持多显示器及副屏负坐标）。"""
        x, y, w, h = rect
        s = self._sct()
        # 夹在完整虚拟桌面 monitors[0] 内（左/上副屏 left/top 可能为负数，绝不能 max(0, x)！）
        v = s.monitors[0]
        vx0, vy0 = v["left"], v["top"]
        vx1, vy1 = vx0 + v["width"], vy0 + v["height"]
        x0 = max(vx0, int(x))
        y0 = max(vy0, int(y))
        x1 = min(vx1, int(x + w))
        y1 = min(vy1, int(y + h))
        shot = s.grab({
            "left": x0, "top": y0,
            "width": max(1, x1 - x0), "height": max(1, y1 - y0),
        })
        return mss_to_bgr(shot)

    def grab_game(self):
        """抓游戏窗口渲染区，返回 (帧, 窗口原点)。

        优先 DWM PrintWindow 后台直抓（零遮挡），不支持时回退 mss 客户区抓取；
        找不到窗口 → 全屏截图 + screen_origin 回退。
        """
        bg = self._grab_window_bg()
        if bg is not None and bg.size > 0:
            rect = self._win_cache.get("rect")
            if rect:
                self.window_origin = (rect[0], rect[1])
            return bg, (0, 0)
        rect = self._win_cache["rect"]
        if rect:
            try:
                x, y, w, h = rect
                if w > 0 and h > 0:
                    self.window_origin = (x, y)
                    return self.grab_region((x, y, w, h)), (0, 0)
            except Exception:
                pass
        return self.grab_screen(), self.locate_window()

    def _roi_reference_size(self):
        ref = self.config.data.get("roi_reference_size") or {}
        try:
            w, h = int(ref.get("w", 0)), int(ref.get("h", 0))
        except Exception:
            return None
        if w > 0 and h > 0:
            return w, h
        return None

    def _build_viewport_mapper(self) -> ViewportMapper:
        ref = self._roi_reference_size()
        if not ref:
            return ViewportMapper(0, 0)
        ref_w, ref_h = ref
        rv = self.config.data.get("roi_reference_viewport") or {}
        try:
            rvx, rvy = int(rv.get("x", 0)), int(rv.get("y", 0))
            rvw, rvh = int(rv.get("w", 0)), int(rv.get("h", 0))
        except Exception:
            rvx, rvy, rvw, rvh = 0, 0, 0, 0
        ref_vp = (rvx, rvy, rvw, rvh) if (rvw > 0 and rvh > 0) else None
        return ViewportMapper(ref_w, ref_h, ref_viewport=ref_vp)

    def detect_and_cache_viewport(self, frame, force: bool = False) -> Viewport:
        """对整帧客户区检测纯游戏画布并按 (w, h) 缓存。

        若缓存的视口含非零黑边（可能是拖拽窗口重绘瞬间抓到的临时黑边），
        每 1.5s 自动重检一次；force=True 时直接用当前最新整帧重检。
        """
        if frame is None or frame.size == 0:
            return Viewport(0, 0, 0, 0, 0, 0)
        h, w = frame.shape[:2]
        key = (w, h)
        now = time.monotonic()
        cached_item = self._vp_cache.get(key)
        if not force and cached_item is not None:
            cached_vp, ts = cached_item
            has_bars = (cached_vp.x > 0 or cached_vp.w < w or (cached_vp.y + cached_vp.h) < h)
            if not has_bars or (now - ts) < 1.5:
                return cached_vp
        # 若命中模拟器内部渲染子窗口，本身已剥离外框标题栏，仅需检测黑边
        strip_top = True
        strip_black = True
        ac = self.active_client
        if ac is not None:
            strip_black = bool(ac.profile.strip_black_bars)
            if ac.render_hwnd != ac.top_hwnd:
                strip_top = False
            else:
                strip_top = bool(ac.profile.strip_top_bar)
        vp = detect_content_viewport(
            frame, strip_top_bar=strip_top, strip_black_bars=strip_black)
        prev_vp = cached_item[0] if cached_item is not None else None
        self._vp_cache[key] = (vp, now)
        if prev_vp != vp and (vp.y > 0 or vp.x > 0 or vp.w != w or vp.h != h):
            print(f"[视口] 窗口 {w}x{h} -> 游戏画布 ({vp.x},{vp.y}) {vp.w}x{vp.h}"
                  f"（缩放 {self._viewport_mapper.card_scale(vp):.2f}x）")
        return vp

    def get_viewport_for_size(self, frame_w, frame_h, frame=None, probe_live=False) -> Viewport:
        """获取指定窗口尺寸的内容视口；必要时从帧或当前窗口探测一次并缓存。"""
        key = (int(frame_w), int(frame_h))
        now = time.monotonic()
        cached_item = self._vp_cache.get(key)
        if cached_item is not None:
            cached_vp, ts = cached_item
            has_bars = (cached_vp.x > 0 or cached_vp.w < key[0] or (cached_vp.y + cached_vp.h) < key[1])
            if not has_bars or (now - ts) < 1.5:
                return cached_vp
        if frame is not None and frame.size > 0 and frame.shape[1] == key[0] and frame.shape[0] == key[1]:
            return self.detect_and_cache_viewport(frame, force=True)
        if probe_live:
            bg = self._grab_window_bg()
            if bg is not None and bg.size > 0 and bg.shape[1] == key[0] and bg.shape[0] == key[1]:
                return self.detect_and_cache_viewport(bg, force=True)
            rect = self._win_cache.get("rect")
            if rect and rect[2] == key[0] and rect[3] == key[1]:
                try:
                    probe_fr = self.grab_region(rect)
                    if probe_fr is not None and probe_fr.size > 0:
                        return self.detect_and_cache_viewport(probe_fr, force=True)
                except Exception:
                    pass
        return Viewport(0, 0, key[0], key[1], key[0], key[1])

    def _scale_roi_for_size(self, roi, frame_w, frame_h, key=None, vp=None):
        r = {k: int(round(roi.get(k, 0))) for k in ("x", "y", "w", "h")}
        if not self._viewport_mapper.valid or frame_w <= 0 or frame_h <= 0:
            return r
        if vp is None:
            vp = self.get_viewport_for_size(frame_w, frame_h)
        return self._viewport_mapper.map_roi(r, vp, key=key)

    def _clip_roi_for_size(self, roi, frame_w, frame_h):
        x0 = max(0, min(frame_w, roi["x"]))
        y0 = max(0, min(frame_h, roi["y"]))
        x1 = max(0, min(frame_w, roi["x"] + roi["w"]))
        y1 = max(0, min(frame_h, roi["y"] + roi["h"]))
        return {"x": x0, "y": y0, "w": max(0, x1 - x0), "h": max(0, y1 - y0)}

    def crop_roi(self, frame, ox, oy, roi, scaled=False, key=None):
        """按 ROI 裁帧。ox/oy 是帧左上角在窗口坐标里的偏移（联合帧为负值）。

        - 整帧路径（ox==0 且 oy==0，帧==窗口/参考分辨率）：自动检测视口并按
          视口+锚点映射 ROI；
        - 联合帧路径（流式抓取，帧是窗口的子区域）：ROI 必须先由调用方缩放到
          窗口坐标再传入，并置 scaled=True 跳过此处的二次缩放（否则参考尺寸与
          实际窗口差 ~1-2% 时会整体偏移 3-12px，牌角错位 → 识别出错）。
        """
        if frame is None or frame.size == 0:
            return frame
        h_frame, w_frame = frame.shape[:2]
        r = roi
        if not scaled and ox == 0 and oy == 0:
            vp = self.get_viewport_for_size(w_frame, h_frame, frame=frame)
            r = self._scale_roi_for_size(roi, w_frame, h_frame, key=key, vp=vp)
        x0 = max(0, min(w_frame, ox + r["x"]))
        y0 = max(0, min(h_frame, oy + r["y"]))
        x1 = max(0, min(w_frame, ox + r["x"] + r["w"]))
        y1 = max(0, min(h_frame, oy + r["y"] + r["h"]))
        return frame[y0:y1, x0:x1]

    # ---------- 阶段横幅检测 ----------
    def _grab_phase_region(self):
        """抓取中央横幅检测区（优先后台无遮挡直抓；不支持时走 mss 客户区）。"""
        pd = self.config.data.get("phase_detector") or {}
        roi = pd.get("center_roi") or {"x": 760, "y": 425, "w": 420, "h": 90}
        bg = self._grab_window_bg()
        if bg is not None and bg.size > 0:
            return self.crop_roi(bg, 0, 0, roi, key="phase_center")
        rect = self._win_cache["rect"]
        if rect:
            try:
                cx, cy, w, h = rect
                if w > 0 and h > 0:
                    vp = self.get_viewport_for_size(w, h, probe_live=True)
                    r = self._scale_roi_for_size(roi, w, h, key="phase_center", vp=vp)
                    r = self._clip_roi_for_size(r, w, h)
                    if r["w"] > 0 and r["h"] > 0:
                        return self.grab_region(
                            (cx + r["x"], cy + r["y"], r["w"], r["h"]))
            except Exception:
                pass
        frame, (ox, oy) = self.grab_game()
        return self.crop_roi(frame, ox, oy, roi, key="phase_center")

    def classify_phase_crop(self, sub):
        """对【已裁好的相位小图】直接做中央横幅分类。

        返回 'dark' | 'bright' | 'white' | 'play'：
        - 区域 std <= std_threshold：无横幅（出牌/静态桌面）→ 'play'
        - mean < dark_max_mean：深色横幅（发牌中/等待买3买4/进贡）→ 'dark'
        - mean < bright_max_mean：亮色横幅（与阶段无关，不门控）→ 'bright'
        - 其余：白屏过渡 → 'white'
        """
        pd = self.config.data.get("phase_detector") or {}
        if not pd.get("enabled", True):
            return "play"
        if sub is None or sub.size == 0:
            return "play"
        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        m = float(gray.mean())
        s = float(gray.std())
        if s <= float(pd.get("std_threshold", 25.0)):
            return "play"
        if m < float(pd.get("dark_max_mean", 110.0)):
            # 真正的【发牌中/等待买3买4/进贡】横幅是黑色半透明胶囊底（大量低色差暗黑像素，
            # 实测 18%~28%）；大厅战绩/结算弹窗是青绿色底+彩色图标（暗黑像素 ~0%），
            # 用 dark_min_black_ratio 过滤掉非黑底弹窗误触发。
            min_blk = float(pd.get("dark_min_black_ratio", 0.05))
            if min_blk > 0:
                b = sub[:, :, 0].astype(np.int16)
                g = sub[:, :, 1].astype(np.int16)
                r = sub[:, :, 2].astype(np.int16)
                chroma = np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)
                black_ratio = float(((gray < 50) & (chroma < 22)).mean())
                if black_ratio < min_blk:
                    return "bright"
            return "dark"
        if m < float(pd.get("bright_max_mean", 240.0)):
            return "bright"
        return "white"

    def classify_phase_frame(self, frame, ox=0, oy=0):
        """对整帧裁出相位 ROI 后分类（replay 离线回放用）。"""
        pd = self.config.data.get("phase_detector") or {}
        if not pd.get("enabled", True):
            return "play"
        if frame is None or frame.size == 0:
            return "play"
        roi = pd.get("center_roi") or {"x": 760, "y": 425, "w": 420, "h": 90}
        sub = self.crop_roi(frame, ox, oy, roi, key="phase_center")
        return self.classify_phase_crop(sub)

    def classify_phase(self):
        """实盘中央横幅检测：抓相位小图后直接分类。

        修复（2026-08-17）：旧实现把相位小图传给 classify_phase_frame，
        后者按 ROI 坐标二次裁剪 → 永远裁空 → 实盘恒返回 'play'，
        发牌横幅永远检不到（录像回测传整帧所以正常）。
        """
        return self.classify_phase_crop(self._grab_phase_region())

    # ---------- 出牌池识别 ----------
    def recognize_hand(self, frame, ox=0, oy=0, threshold=0.7):
        """识别己方手牌区，按牌位去重（每张牌只取分数最高的字形），返回 Counter。

        手牌每张牌只有一个点数字形（左上角），但其下方常有花色/底角小字形，
        会在 0.5~0.6 分被误认。用 0.7 阈值滤掉噪声 + 按 (x,y) 邻近去重，
        保证每张实体牌只计一次。
        多分辨率适配：裁出后先等比归一化到参考手牌区高度（如 333px），
        确保特殊牌缩放范围、glyph_blobs 尺寸门限和去重间距在 720p~4K 下全部一致。
        """
        roi = self.config.data.get("roi", {}).get("hand_region_self")
        if not roi or not roi.get("w"):
            return Counter()
        # 锁定/手牌扫描时用当前整帧强刷一次视口，避免使用拖拽窗口瞬间缓存的过期黑边
        if ox == 0 and oy == 0 and frame is not None and frame.size > 0:
            self.detect_and_cache_viewport(frame, force=True)
        sub = self.crop_roi(frame, ox, oy, roi, key="hand_region_self")
        if sub is None or sub.size == 0:
            return Counter()
        thumb = self._region_thumb(sub)
        if thumb is not None and "hand" in self._read_cache:
            if self._thumb_same(thumb, self._read_cache["hand"][0]):
                return self._read_cache["hand"][1]
        # 等比归一化到参考手牌区高度（使 720p / 1080p / 2K / 4K 进入同一像素尺度）
        ref_h = int(roi.get("h", 0))
        sh, sw = sub.shape[:2]
        if ref_h > 0 and sh > 0 and abs(sh - ref_h) / float(ref_h) > 0.025:
            scale = ref_h / float(sh)
            nw = max(1, int(round(sw * scale)))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            sub = cv2.resize(sub, (nw, ref_h), interpolation=interp)
        cands = []  # (score, key, cx, cy, is_special)
        # 特殊牌只可能在手牌最左端（牌序 鹰>大王>小王>2…，王鹰必排最左）。
        # 区域缩半再匹配：大模板(135×35)对全图 15 尺度彩色匹配要 20s，缩半后 ~0.4s。
        # 实拍低分辨率：真鹰 0.59~0.60、真大王 0.66~0.72、真小王 0.91~0.93。
        # 阈值定标（全片诊断）：0.50 会让帧53-628 冒假大王(×5/×6)；0.55 是甜点——
        # 开局发牌动画[帧27-52]读出完整 53张(鹰×1大王×3小王×1)，后续只漏不假。
        # 玩家真实开局手牌 = 52+送3 = 53张（含 鹰×1 大王×3 小王×1）。
        SPECIAL_DETECT = 0.55
        SPECIAL_KEEP = 0.55
        zone = sub[:, :min(650, sub.shape[1])]
        small = cv2.resize(zone, (zone.shape[1] // 2, zone.shape[0] // 2),
                           interpolation=cv2.INTER_AREA)
        for key, score, x, y, w, h in self.recognizer.detect_special(
                small, threshold=SPECIAL_DETECT, scales=np.linspace(0.42, 0.62, 7)):
            # 大小王模板竖长(高~132px)，若用整框中心 cy 会偏下到 ~94px，与下排牌角(~178px)
            # 垂直间距 <90px 而被误杀；改用左上角牌角中心 (y + min(h/2, 22))*2，与普通牌角对齐。
            cands.append((score, key, (x + w / 2) * 2, (y + min(h / 2, 22)) * 2, True))
        for bx, by, bw, bh, _n in merge_h_blobs(glyph_blobs(sub)):
            crop = tight_crop(sub, (bx, by, bw, bh, bw * bh))
            key, score = self.recognizer.recognize(crop, 0.45)
            # 特殊牌走 detect_special 彩色匹配，灰度字形可能误中其池子尺度模板
            if key and key not in ("大王", "小王", "鹰"):
                cx, cy = bx + bw / 2, by + bh / 2
                cands.append((score, key, cx, cy, False))
        cands.sort(key=lambda c: c[0], reverse=True)  # 分数从高到低
        kept = []
        for score, key, cx, cy, is_sp in cands:
            if is_sp:
                if score < SPECIAL_KEEP:
                    continue
            else:
                if score < threshold:
                    continue
            if any(abs(cx - kx) < 40 and abs(cy - ky) < 70 for _, _, kx, ky, _ in kept):
                continue
            kept.append((score, key, cx, cy, is_sp))
        result = Counter(k for _, k, _, _, _ in kept)
        self._read_cache["hand"] = (thumb, result)
        return result

    def _recognize_pool_detailed(self, roi_img, threshold=0.70):
        """识别一块出牌池 ROI 图（已裁切），返回 (boxes, extra)。

        boxes: [(x, y, w, h, key), ...]，坐标在 ROI 内，供 YOLO 训练集自动打标。
        extra: Counter，只计数无可靠包围盒的牌（挂王遮挡 JOK 片段），不参与打标。

        阈值说明（与旧 recognize_pool_img 一致）：
        阈值 0.70 + 字形过滤：真牌角模板重裁后 0.85+（实测最低 0.72，如 10）；
        牌堆右侧的"张数"UI 小标签会以 0.62~0.67 误中 9、底部花色小符号 0.4~0.6、
        底部小字形高约 21px 会被 height>=24 过滤；低清合并大块面积>900 被过滤。
        阈值从 0.6 提到 0.70：伪字形全在 0.67 以下，真牌最低 0.72，分离安全。

        大王/小王特殊处理：它们的角字形是细窄(宽<15)且纵向很长(跨度>45px)
        的断裂竖列，逐块对不上模板 → 按 x 分槽后整列合并成一块再匹配池子
        尺度模板（templates/*_auto_pool.png）。

        鹰特殊处理：鹰是红色圆章白字，不属于暗色字形块，先走彩色多尺度
        模板匹配计数，再继续识别普通字形。
        """
        if roi_img is None or roi_img.size == 0:
            return [], Counter()
        boxes = []
        extra = Counter()
        blobs = glyph_blobs(roi_img)

        def _is_card_face(crop):
            """真字形 crop 在亮牌面上；牌背碎片是暗底，均值显著偏低。"""
            return float(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).mean()) >= POOL_GLYPH_MIN_MEAN
        used = set()
        dawang_x = []  # 窄列检出的大王 x 中心，供挂王遮挡检测去重
        xiaowang_x = []  # 窄列检出的小王 x 中心，同上
        # 鹰阈 0.72→0.50：实拍中鹰章（红章）被录成淡橙/去饱和，彩色模板只匹配到
        # 0.53~0.58。全片抽样审计：0.50 下只有 4 处真实鹰章命中，无任何误报。
        eagle_hits = self.recognizer.detect_eagles(
            roi_img, threshold=0.50, scales=np.linspace(0.45, 0.8, 8))
        for _, _score, ex, ey, ew, eh in eagle_hits:
            boxes.append((ex, ey, ew, eh, "鹰"))
        # 1) 窄长竖列 = 大王/小王：宽<15 的碎片 ≥2 块 且 纵向跨度>45px。
        #    只按窄块分槽：底部"张数"标签(宽~48)、鹰章是非窄块，若参与分槽会把
        #    相邻两张王卡的竖列搭桥并成一槽，裁剪框被撑到整片区域 → 识别失败。
        narrow_idx = [i for i, b in enumerate(blobs) if 10 <= b[3] and b[2] < 15]
        narrow_idx.sort(key=lambda i: blobs[i][0])
        slots = []
        for i in narrow_idx:
            if not slots or blobs[i][0] - blobs[slots[-1][-1]][0] >= 25:
                slots.append([i])
            else:
                slots[-1].append(i)
        for slot in slots:
            if len(slot) < 2:
                continue
            ys = [blobs[b][1] for b in slot]
            ye = [blobs[b][1] + blobs[b][3] for b in slot]
            if max(ye) - min(ys) <= 45:
                continue
            x0 = min(blobs[b][0] for b in slot); y0 = min(blobs[b][1] for b in slot)
            x1 = max(blobs[b][0] + blobs[b][2] for b in slot)
            y1 = max(blobs[b][1] + blobs[b][3] for b in slot)
            pad = max(4, min(x1 - x0, y1 - y0) // 4)
            cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
            cx1, cy1 = min(roi_img.shape[1], x1 + pad), min(roi_img.shape[0], y1 + pad)
            crop = roi_img[cy0:cy1, cx0:cx1]
            key, score = self.recognizer.recognize(crop, 0.5)
            if key in ("大王", "小王") and _is_card_face(crop):
                # 大王/小王模板在窄列上分数常只差 0.02（如 654 帧 小王0.75 vs 大王0.73），
                # 靠笔画颜色定夺：蓝=大王、灰=小王，比模板分可靠。
                if stroke_blue(crop):
                    key = "大王"
                    dawang_x.append((x0 + x1) / 2)
                else:
                    key = "小王"
                    xiaowang_x.append((x0 + x1) / 2)
                boxes.append((cx0, cy0, cx1 - cx0, cy1 - cy0, key))
                # 裁剪框覆盖到的所有块（含鹰章、底部标签）标记已用，避免常规路径重复识别
                for i, b in enumerate(blobs):
                    if (b[0] < cx1 and b[0] + b[2] > cx0
                            and b[1] < cy1 and b[1] + b[3] > cy0):
                        used.add(i)
        # 2) 常规 per-blob 逐字形识别（先合并水平相邻块，'10' 的 '1'/'0' 才认得出）
        #    大王/小王/鹰 走专用通道（窄列 slot + detect_eagles），灰度字形会误报
        #    （空池里一条窄竖线也能以 0.6~0.7 误中大王模板），这里一律排除。
        #    窄长王列碎片（宽<15 高≥40）单独剔除：它们不是普通牌角，窄列分槽检测
        #    因跨距≤45 漏出时会被误认成数字。'10' 的 '1' 经合并后组宽≥15 不受影响。
        regular = [b for i, b in enumerate(blobs) if i not in used]
        # 池子尺度相邻牌角只隔 ~4px，gap=4 会把两张牌并成一组；用 max_w=40 拒绝跨牌合并
        for bx, by, bw, bh, n in merge_h_blobs(regular, max_w=40):
            if bh < 24 or (n == 1 and bw * bh > 900):
                continue
            if bw < POOL_NARROW_TALL_MIN_W and bh >= POOL_NARROW_TALL_MIN_H:
                continue
            crop = tight_crop(roi_img, (bx, by, bw, bh, bw * bh))
            # 真 A 角字形会塌到 0.6x，但它们都在顶部牌角带且是完整亮牌角；
            # 伪字形（窄/短/在牌角带外）不满足这些条件 → 仅此情形放宽阈值
            corner_like = (by < POOL_CORNER_MAX_Y
                           and bw >= POOL_CORNER_MIN_W
                           and bh >= POOL_CORNER_MIN_H)
            thr = POOL_CORNER_RELAX_THRESHOLD if corner_like else POOL_REGULAR_THRESHOLD
            key, score = self.recognizer.recognize(crop, thr, keys=POOL_REGULAR_KEYS)
            if (key and key not in ("大王", "小王", "鹰")
                    and _is_card_face(crop)):
                boxes.append((bx, by, bw, bh, key))
        # 3) 挂王遮挡：大王_1.png / 小王_0.png（JOK 片段）灰度裸模板匹配整池。
        #    挂王时王被盖只剩 JOK 片段，窄列合并触发不了，但片段模板遮挡态 0.93+。
        #    大小王 JOK 命中按 x 簇合并、簇内取分高者（同一张王卡物理上只可能被
        #    一个片段模板命中），再与窄列检出的王按 x 去重（654 帧双通道都命中）。
        #    亮度过滤：小王_0.png 是竖长条(20x54)，对空池残留暗块也能 0.975 误报
        #    （610 帧暗区均值94 vs 真实王卡 192，score 同为 0.97x）→ 要求命中区在
        #    亮牌面上(_is_card_face)，160 阈值干净分离。
        #    这些命中已经用于生产计数；对 YOLO 数据集也吐"可见 JOKER 片段"框，
        #    否则含王/鹰的池子会漏掉大王/小王训练标签。框只覆盖可见字形，避免
        #    把被遮挡区域也标进去。
        gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
        jok_hits = []  # (cx, score, key, x, y, w, h)
        if blobs:  # 空池（无暗色字形）不可能有王卡/JOK 片段 → 跳过全池匹配（~0.3s）
            for key in ("大王", "小王"):
                tpls = self.recognizer.color_templates.get(key)
                if not tpls:
                    continue
                tpl_g = cv2.cvtColor(tpls[0], cv2.COLOR_BGR2GRAY)
                for scale in POOL_JOK_SCALES:
                    w = int(tpl_g.shape[1] * scale); h = int(tpl_g.shape[0] * scale)
                    if w <= 0 or h <= 0 or w >= gray.shape[1] or h >= gray.shape[0]:
                        continue
                    t = cv2.resize(tpl_g, (w, h),
                                   interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
                    res = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED)
                    ys, xs = np.where(res >= POOL_JOK_THRESHOLD)
                    for y, x in zip(ys, xs):
                        if not _is_card_face(roi_img[y:y + h, x:x + w]):
                            continue
                        jok_hits.append((x + w / 2, float(res[y, x]), key,
                                         int(x), int(y), int(w), int(h)))
        jok_hits.sort()
        clusters = []  # [(cx, score, key, x, y, w, h)]
        for cx, s, key, x, y, w, h in jok_hits:
            if clusters and abs(cx - clusters[-1][0]) < 40:
                if s > clusters[-1][1]:
                    clusters[-1] = (clusters[-1][0], s, key, x, y, w, h)
            else:
                clusters.append((cx, s, key, x, y, w, h))
        for cx, _, key, x, y, w, h in clusters:
            overlap_king = None
            for i, b in enumerate(boxes):
                if b[4] not in ("大王", "小王"):
                    continue
                bx, by, bw, bh, _bk = b
                if (abs(cx - (bx + bw / 2)) < 40
                        and x < bx + bw and x + w > bx
                        and y < by + bh and y + h > by):
                    overlap_king = i
                    break
            if overlap_king is not None:
                bx, by, bw, bh, _old_key = boxes[overlap_king]
                boxes[overlap_king] = (bx, by, bw, bh, key)
            else:
                boxes.append((x, y, w, h, key))
        return boxes, extra

    def recognize_pool_with_positions(self, roi_img, threshold=0.70):
        """识别一块出牌池 ROI 图，返回 [(x, y, w, h, key), ...]（坐标在 ROI 内）。

        供 YOLO 训练集自动打标 / 调试可视化。识别主键与 recognize_pool_img 一致，
        但挂王遮挡的 JOK 残字无可靠包围盒，不在返回里。
        """
        boxes, _ = self._recognize_pool_detailed(roi_img, threshold)
        return boxes

    def recognize_pool_img(self, roi_img, threshold=0.70):
        """识别一块出牌池 ROI 图（已裁切），返回 Counter。

        与 _recognize_pool_detailed 同源：boxes 计数 + 无框 extra（JOK 遮挡）合计。
        """
        boxes, extra = self._recognize_pool_detailed(roi_img, threshold)
        cnt = Counter(k for _, _, _, _, k in boxes)
        cnt += extra
        return cnt

    def _recognize_pool_cached(self, label, img, threshold=0.70):
        """池子识别 + 区域缩略图缓存：区域像素没变 → 复用上次结果，省掉模板匹配。

        实盘轮询与全帧路径共用。池子内容稳定时每轮只抓图不做识别；出牌落地后
        一轮识别出新值、下一轮缓存命中即稳定提交，把出牌到记录的延迟压到亚秒级。
        """
        thumb = self._region_thumb(img)
        key = ("pool", label)
        if thumb is not None and key in self._read_cache:
            if self._thumb_same(thumb, self._read_cache[key][0], tol=self._pool_cache_tol):
                if self._pool_debug:
                    print(f"[池识别] {label} cache {dict(self._read_cache[key][1])}")
                return self._read_cache[key][1]
        t0 = cv2.getTickCount()
        if self._pool_yolo is not None:
            if hasattr(self._pool_yolo, "_ref_pool_h"):
                cnt = self._pool_yolo.recognize(img, label=label)
            else:
                cnt = self._pool_yolo.recognize(img)
        else:
            cnt = self.recognize_pool_img(img, threshold)
        if self._pool_debug:
            dt = (cv2.getTickCount() - t0) * 1000.0 / cv2.getTickFrequency()
            print(f"[池识别] {label} infer {dt:.1f}ms {dict(cnt)}")
        if thumb is not None:
            self._read_cache[key] = (thumb, cnt)
        return cnt

    def _recognize_pool_when_settled(self, label, img, threshold=0.70,
                                     allow_infer=True):
        """轻量变化检测 + 推理前稳定门。

        返回 (Counter, ready, inferred)：
        - ready=True：当前图像已有可用识别结果，可交给 diff_pools；
        - ready=False：画面仍在变化，Counter 只是上次已识别值，不能累加去抖次数；
        - inferred=True：本次实际运行了模型，用于限制单轮 CPU 峰值。

        所有池子都经过这个门，因此非预期玩家的烧牌也会被触发；
        出牌顺序只需用于以后的候选优先级，不作为排他条件。
        """
        thumb = self._region_thumb(img)
        key = ("pool", label)
        cached = self._read_cache.get(key)
        cached_cnt = cached[1] if cached is not None else Counter()

        if thumb is None or self._pool_visual_stable_polls <= 1:
            self._pool_pending.pop(label, None)
            return self._recognize_pool_cached(label, img, threshold), True, True

        if cached is not None and self._thumb_same(
                thumb, cached[0], tol=self._pool_cache_tol):
            self._pool_pending.pop(label, None)
            if self._pool_debug:
                print(f"[池识别] {label} cache {dict(cached_cnt)}")
            return cached_cnt, True, False

        pending = self._pool_pending.get(label)
        if pending is not None and self._thumb_same(
                thumb, pending[0], tol=self._pool_cache_tol):
            hits = pending[1] + 1
        else:
            hits = 1
        self._pool_pending[label] = (thumb, hits)

        if hits < self._pool_visual_stable_polls:
            if self._pool_debug:
                print(f"[池变化] {label} 等待稳定 "
                      f"{hits}/{self._pool_visual_stable_polls}")
            return cached_cnt, False, False

        # 稳定空池可用与 YOLO 入口相同的字形/红色预检直接确认，
        # 无需占用本轮模型配额。这保证“顶牌池回收 + 其他玩家烧牌”
        # 同时发生时，清桌事件不会比出牌事件晚一轮。
        if getattr(self, "_pool_yolo", None) is not None:
            chk_img = img
            ih, iw = img.shape[:2]
            if ih > 0 and (ih < 85 or ih > 155):
                sc = 115.0 / float(ih)
                chk_img = cv2.resize(
                    img, (max(1, int(round(iw * sc))), 115),
                    interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
            if not glyph_blobs(chk_img) and not roi_has_red(chk_img):
                cnt = Counter()
                self._read_cache[key] = (thumb, cnt)
                self._pool_pending.pop(label, None)
                if self._pool_debug:
                    print(f"[池识别] {label} empty-fast {{}}")
                return cnt, True, False
        if not allow_infer:
            if self._pool_debug:
                print(f"[池变化] {label} 已稳定，等待下轮推理")
            return cached_cnt, False, False

        self._pool_pending.pop(label, None)
        return self._recognize_pool_cached(label, img, threshold), True, True

    def read_pool(self, frame, ox, oy, roi, threshold=0.70, label=None):
        """从整帧里裁出池子 ROI 再识别（test CLI / 全帧路径用）。"""
        sub = self.crop_roi(frame, ox, oy, roi, key=label)
        if label is not None:
            return self._recognize_pool_cached(label, sub, threshold)
        return self.recognize_pool_img(sub, threshold)

    def read_pools(self, frame=None, ox=0, oy=0):
        if frame is None:
            frame, (ox, oy) = self.grab_game()
        pools = (self.config.data.get("roi", {}).get("played_pools") or {})
        result = {}
        for label, roi in pools.items():
            if roi:
                result[label] = self.read_pool(frame, ox, oy, roi, label=label)
        self.last_pool = result
        return result

    def grab_pools_direct(self):
        """只抓 5 个出牌池的小区域（不经整帧），避免游戏渲染时大区域抓屏卡顿。

        窗口命中 → 按客户区原点 + ROI 偏移逐池抓取；未命中 → 全帧回退。
        逐池识别带区域缩略图缓存：池子静态时只抓图不做模板匹配（实盘轮询的主
        开销在 5 池全量识别，绕开缓存会让每轮 ~1.5s、出牌延迟 ~3s）。
        返回 (current, direct_flag)，direct_flag=True 表示走的逐池直抓。
        """
        m = self.find_game_window_match()
        pools = self.config.data.get("roi", {}).get("played_pools") or {}
        if m is not None:
            self.active_client = m
            try:
                cx, cy, _w, _h = self.window_client_rect(m.render_hwnd)
                if _w > 0 and _h > 0:
                    vp = self.get_viewport_for_size(_w, _h, probe_live=True)
                    current = {}
                    for label, roi in pools.items():
                        if not roi:
                            continue
                        r = self._scale_roi_for_size(roi, _w, _h, key=label, vp=vp)
                        r = self._clip_roi_for_size(r, _w, _h)
                        if not r["w"] or not r["h"]:
                            current[label] = Counter()
                            continue
                        img = self.grab_region((cx + r["x"], cy + r["y"], r["w"], r["h"]))
                        current[label] = self._recognize_pool_cached(label, img)
                    self.last_pool = current
                    return current, True
            except Exception:
                pass
        return self.read_pools(), False

    def grab_pool_regions(self):
        """只抓 5 个出牌池的小区域（不识别），返回 {label: bgr}。

        优先 DWM PrintWindow 后台直抓（零遮挡），不支持时回退 mss 逐池抓图。
        """
        pools = self.config.data.get("roi", {}).get("played_pools") or {}
        bg = self._grab_window_bg()
        if bg is not None and bg.size > 0:
            regions = {}
            for label, roi in pools.items():
                if not roi:
                    continue
                sub = self.crop_roi(bg, 0, 0, roi, key=label)
                if sub is not None and sub.size > 0:
                    regions[label] = sub
            return regions
        rect = self._win_cache["rect"]
        if rect:
            try:
                cx, cy, _w, _h = rect
                if _w > 0 and _h > 0:
                    vp = self.get_viewport_for_size(_w, _h, probe_live=True)
                    regions = {}
                    for label, roi in pools.items():
                        if not roi:
                            continue
                        r = self._scale_roi_for_size(roi, _w, _h, key=label, vp=vp)
                        r = self._clip_roi_for_size(r, _w, _h)
                        if not r["w"] or not r["h"]:
                            continue
                        regions[label] = self.grab_region(
                            (cx + r["x"], cy + r["y"], r["w"], r["h"]))
                    return regions
            except Exception:
                pass
        return None

    def pool_union_geometry(self, frame_w, frame_h, vp=None):
        """5 池（+阶段横幅区，若启用）缩放后的包围盒 (x0, y0, x1, y1)。

        无可用 ROI 返回 None。流式调度用它一次抓取覆盖全部区域，替代逐池多次 mss 调用。
        """
        pools = self.config.data.get("roi", {}).get("played_pools") or {}
        pd = self.config.data.get("phase_detector") or {}
        if vp is None:
            vp = self.get_viewport_for_size(frame_w, frame_h)
        rects = []
        for label, roi in pools.items():
            if not roi or not roi.get("w"):
                continue
            rects.append(self._scale_roi_for_size(roi, frame_w, frame_h, key=label, vp=vp))
        if pd.get("enabled", True) and pd.get("center_roi"):
            rects.append(self._scale_roi_for_size(
                pd["center_roi"], frame_w, frame_h, key="phase_center", vp=vp))
        if not rects:
            return None
        x0 = min(r["x"] for r in rects)
        y0 = min(r["y"] for r in rects)
        x1 = max(r["x"] + r["w"] for r in rects)
        y1 = max(r["y"] + r["h"] for r in rects)
        return (x0, y0, x1, y1)

    def grab_union_frame(self):
        """一次抓取覆盖 5 池+阶段横幅区的包围盒。

        优先 DWM PrintWindow 后台直抓（零遮挡，窗口被盖住照样精准识别），
        不支持时自动回退 mss 区域抓图。
        """
        bg = self._grab_window_bg()
        if bg is not None and bg.size > 0:
            bh, bw = bg.shape[:2]
            vp = self.get_viewport_for_size(bw, bh, frame=bg)
            geo = self.pool_union_geometry(bw, bh, vp=vp)
            if geo:
                x0, y0, x1, y1 = geo
                x0 = max(0, min(bw - 1, x0))
                y0 = max(0, min(bh - 1, y0))
                x1 = max(x0 + 1, min(bw, x1))
                y1 = max(y0 + 1, min(bh, y1))
                sub = bg[y0:y1, x0:x1]
                if sub is not None and sub.size > 0:
                    return sub, -x0, -y0, True
        rect = self._win_cache["rect"]
        if rect:
            cx, cy, w, h = rect
            if w > 0 and h > 0:
                vp = self.get_viewport_for_size(w, h, probe_live=True)
                geo = self.pool_union_geometry(w, h, vp=vp)
                if geo:
                    x0, y0, x1, y1 = geo
                    frame = self.grab_region(
                        (cx + x0, cy + y0, max(1, x1 - x0), max(1, y1 - y0)))
                    if frame is not None and frame.size:
                        return frame, -x0, -y0, True
        return None, 0, 0, False

    def recognize_pool_regions(self, regions, update_last=True, settle=False):
        """对已抓好的池子区域逐池识别，返回 (current, ready_labels)。

        识别是纯 CPU/ONNX、不碰 mss，可在锁外执行以缩短锁占用。
        update_last=False 时调用方应在自己的线程锁里写回 last_pool。

        settle=True 用于实盘轮询：只对画面已连续稳定的变化池运行模型。
        ready_labels 中的结果才能交给 diff_pools，避免动画期间用旧值
        误累加“连续稳定”次数。锁定/基线路径保持 settle=False 立即识别。
        """
        current = {}
        ready_labels = set()
        infer_count = 0
        for label, img in regions.items():
            if settle:
                unlimited = self._pool_max_infers_per_poll == 0
                cnt, ready, inferred = self._recognize_pool_when_settled(
                    label, img, allow_infer=(unlimited or infer_count <
                                             self._pool_max_infers_per_poll))
                current[label] = cnt
                if ready:
                    ready_labels.add(label)
                if inferred:
                    infer_count += 1
            else:
                current[label] = self._recognize_pool_cached(label, img)
                ready_labels.add(label)
        if update_last:
            self.last_pool = current
        return current, ready_labels

    def diff_pools(self, current):
        """稳定认定后提交完整池子值（非差分）。识别与结果解耦，识别层只报
        "当前池子稳定地是什么"，结果层信任整手；识别不准靠加强识别，不补漏。

        - 稳定：连续 stable_polls 次读数相同才认定。录屏实测动画中间态只停留
          1 帧（100ms）、正常一手稳定 8+ 帧、清空边界手如帧29 {2:1} 稳定 2 帧，
          stable_polls=2 恰好把 1 帧中间态挡在门外、2 帧边界手收进来。
        - 提交：池子稳定值 ≠ 基线 → 完整值 = 该池最新一手，整手提交。
          不用差分（cnt-baseline）：692 下家两手都含 1 鹰，差分 1-1=0 会把
          第二手的鹰吃掉；完整值提交则每手所有牌都记。
        - 回收/清空：池子稳定为空 且 基线有牌 → 确认回收，重置该池基线
          （否则同牌型再出的新一手会漏记）；单次瞬时空读不重置避免误计。
        - 新一轮：不再靠"全部对手池同时清空"判定——中局压牌链回收全场也会
          短暂全空，会被误判成新一轮 → 同一手牌重复计。新一轮由发牌横幅
          （PhaseGate enter）驱动，调用方负责 reset_pool_baselines + 通知规则层，
          这里 all_cleared 恒为 False，只保留每池的回收重置。
        """
        new = {}
        cleared = []
        for label, cnt in current.items():
            # 稳定计数：内容变了（含"变空"）就从头数，连续 stable_polls 次相同才算稳定
            if cnt == self._stable_pool.get(label):
                self._stable_hits[label] = self._stable_hits.get(label, 0) + 1
            else:
                self._stable_pool[label] = cnt
                self._stable_hits[label] = 1
            if not cnt:
                # 空读已稳定 且 基线还有牌 → 确认回收，重置基线
                # （否则同牌型再出的新一手会漏记；单次瞬时空读不重置避免重复计牌）
                if (self._stable_hits[label] >= self.stable_polls
                        and self.pool_baseline.get(label)):
                    cleared.append(label)
                    self.pool_baseline[label] = Counter()
                continue
            if self._stable_hits[label] >= self.stable_polls:
                base = self.pool_baseline.get(label, Counter())
                if cnt != base:
                    self.pool_baseline[label] = Counter(cnt)
                    new[label] = dict(cnt)
        return new, cleared, False

    def warm(self, current):
        """锁定后预热：把当前池子内容设为基线，去抖状态对齐，避免把锁定瞬间
        已摆出的牌误减成"新打出"。"""
        base = {k: Counter(v) for k, v in current.items()}
        self.pool_baseline = dict(base)
        self.last_pool = current
        self._stable_pool = dict(base)
        self._stable_hits = {k: 0 for k in base}
        self._pool_pending.clear()

    def reset_pool_baselines(self):
        """新一轮发牌横幅进入时调用：清空池子基线/去抖状态，避免把上一轮的
        残留牌误判成新出牌。last_pool 保留（规则层查全场空仍需它）。"""
        self.pool_baseline = {}
        self._stable_pool = {}
        self._stable_hits = {}
        getattr(self, "_pool_pending", {}).clear()

    def reset(self):
        self.last_pool = {}
        self.pool_baseline = {}
        self._stable_pool = {}
        self._stable_hits = {}
        self._pool_pending.clear()
        self._read_cache.clear()


class PhaseGate:
    """阶段门控状态机（main.py 实盘与 replay.py 回放共用，避免两处逻辑分叉）。

    在【发牌中】【等待买3买4】【进贡】等深色横幅期间暂停出牌池识别，避免
    买/送牌动画被误判成出牌；横幅结束后恢复识别。只对 config.phase_detector
    gate_on 列出的横幅类型门控（默认 ['dark']，亮色横幅与阶段无关且与真出牌
    重叠，绝不能门控）。

    - 进入门控：连续 gate_enter_polls 帧命中门控横幅（防 1 帧杂音）
    - 退出门控：连续 gate_exit_polls 帧"无横幅出牌"（中间亮色横幅/白屏不算
      出牌，避免买3买4动画里的亮色闪烁提前放行）
    - 首次退出门控需重置池子基线（吸收买3买4残留）；中局门控结束保留基线，
      避免把门控期间新出现的真出牌当基线吸收掉。
    """

    def __init__(self, config):
        pd = config.data.get("phase_detector") or {}
        self.enabled = pd.get("enabled", True)
        self.gate_types = set(pd.get("gate_on") or ["dark"])
        self.enter_polls = max(1, int(pd.get("gate_enter_polls", 2)))
        self.exit_polls = max(1, int(pd.get("gate_exit_polls", 2)))
        self.gated = False
        self._dark_streak = 0
        self._play_streak = 0
        self._did_ungate_warm = False

    def reset(self):
        self.gated = False
        self._dark_streak = 0
        self._play_streak = 0
        self._did_ungate_warm = False

    def update(self, phase):
        """按当前阶段更新门控状态。phase: 'dark'|'bright'|'white'|'play'。

        返回 'enter'（本帧进入门控）| 'exit_warm'（退出门控且应重置池子基线）
        | 'exit_noop'（退出门控但保留基线）| None（无状态变化）。
        """
        if not self.enabled:
            self.gated = False
            return None
        if phase in self.gate_types:
            self._dark_streak += 1
        else:
            self._dark_streak = 0
        if phase == "play":
            self._play_streak += 1
        else:
            self._play_streak = 0
        if not self.gated and self._dark_streak >= self.enter_polls:
            self.gated = True
            return "enter"
        if self.gated and self._play_streak >= self.exit_polls:
            self.gated = False
            if not self._did_ungate_warm:
                self._did_ungate_warm = True
                return "exit_warm"
            return "exit_noop"
        return None


def run_test(path, config):
    engine = VisionEngine(config)
    frame = imread_unicode(path)
    H, W = frame.shape[:2]
    print(f"截图 {W}x{H}")

    hand = config.data.get("roi", {}).get("hand_region_self")
    if hand:
        sub = engine.crop_roi(frame, 0, 0, hand)
        cards = engine.recognizer.recognize_roi(sub, 0.5)
        # 按位置排序（y 中轴，再 x），便于和画面比对
        from .recognizer import glyph_blobs, tight_crop
        items = []
        for blob in glyph_blobs(sub):
            crop = tight_crop(sub, blob)
            key, score = engine.recognizer.recognize(crop, 0.5)
            if key:
                items.append((blob[1] + blob[3] / 2, blob[0], key, round(score, 2)))
        items.sort(key=lambda t: (t[0], t[1]))
        print("\n手牌区识别结果（按位置从上到下、左到右）:")
        for y, x, key, score in items:
            print(f"  牌型 {key:<4} 置信度 {score}  位置({x},{int(y)})")

    pools = config.data.get("roi", {}).get("played_pools") or {}
    if pools:
        print("\n出牌池识别结果:")
        for label, roi in pools.items():
            if not roi:
                print(f"  {label}: 未配置ROI")
                continue
            cards = engine.read_pool(frame, 0, 0, roi)
            print(f"  {label}: {dict(cards)}")


def cmd_list():
    """枚举可见窗口标题，帮助确认游戏窗口的真实标题（微信小游戏可能挂在微信进程下）。"""
    print("可见顶层窗口（标题非空）:")
    found = 0
    for hwnd, title, cls in _enum_visible_windows():
        if not title.strip():
            continue
        found += 1
        print(f"  hwnd={hwnd}  标题={title!r}  类={cls!r}")
    if found == 0:
        print("  (没有找到任何带标题的可见窗口)")


def cmd_locate(config):
    engine = VisionEngine(config)
    m = engine.find_game_window_match()
    if m is None:
        sel = config.data.get("client_profile", "auto")
        print(f"client_profile={sel!r} 未命中任何可见游戏/模拟器窗口")
        print("提示: 先运行 python -m app.vision_engine clients 或 list 查看当前窗口")
        return
    tx, ty, tw, th = engine.window_screen_rect(m.top_hwnd)
    rx, ry, rw, rh = engine.window_client_rect(m.render_hwnd)
    print(f"命中客户端: {m.profile.name} (id={m.profile.id}, layout={m.profile.layout})")
    print(f"  顶层窗口: hwnd={m.top_hwnd}  标题={m.title!r}  类={m.cls!r}  外框=({tx},{ty},{tw}x{th})")
    if m.render_hwnd != m.top_hwnd:
        print(f"  渲染子窗: hwnd={m.render_hwnd}  类={m.render_cls!r}  画面区=({rx},{ry},{rw}x{rh}) [已自动剥离工具栏]")
    else:
        print(f"  客户区  : ({rx},{ry},{rw}x{rh})")


def cmd_clients(config):
    """扫描当前系统所有已匹配的多客户端（微信小游戏 / 腾讯手游助手 / 雷电 / MuMu / 夜神 / 蓝叠 / scrcpy）。"""
    engine = VisionEngine(config)
    visible = _enum_visible_windows()
    matches = match_client_windows(
        visible,
        engine._profiles,
        selected_id="auto",
        self_pid=os.getpid(),
        pid_fn=_window_pid,
        rect_fn=engine.window_client_rect,
        legacy_title_kw=(config.data.get("window_title_contains", "") or "").strip(),
        legacy_class_kw=(config.data.get("window_class_contains", "") or "").strip(),
    )
    print(f"已注册客户端预设 ({len(engine._profiles)} 个): " + ", ".join(engine._profiles.keys()))
    if not matches:
        print("当前未检测到运行中的游戏/模拟器窗口。")
        print("提示: 运行 python -m app.vision_engine list 可查看所有可见窗口标题与类名。")
        return
    print(f"\n检测到 {len(matches)} 个候选客户端（按优先级排序）：")
    for idx, m in enumerate(matches, 1):
        rx, ry, rw, rh = engine.window_client_rect(m.render_hwnd)
        tag = " [默认选中]" if idx == 1 else ""
        child_info = (f" -> 渲染子窗 {m.render_cls} ({rw}x{rh})"
                      if m.render_hwnd != m.top_hwnd else f" ({rw}x{rh})")
        print(f"  {idx}. {m.profile.name} (id={m.profile.id}, score={m.score:.1f}){tag}")
        print(f"     标题={m.title!r}  类={m.cls!r}{child_info}")


def cmd_preview(config, out_path="layout_preview.png", src_path=None):
    """抓取实时游戏窗口（或指定图片），叠加内容视口与全部 ROI 框并输出诊断图。"""
    engine = VisionEngine(config)
    if src_path:
        frame = imread_unicode(src_path)
        if frame is None or frame.size == 0:
            print(f"无法读取图片: {src_path}")
            return
        src_desc = f"图片 {src_path}"
    else:
        rect = engine.refresh_window_cache(force=True)
        if not rect:
            print("未找到目标窗口，请先打开目标客户端窗口，或传入截图路径：")
            print("  python -m app.vision_engine preview [输出图.png] [输入截图.png]")
            return
        frame, _ = engine.grab_game()
        src_desc = f"实时窗口 {rect[2]}x{rect[3]} @ ({rect[0]},{rect[1]})"

    h, w = frame.shape[:2]
    vp = engine.detect_and_cache_viewport(frame)
    c_scale = engine._viewport_mapper.card_scale(vp)
    vis = frame.copy()

    # 1) 纯游戏画布视口（青色粗框）
    cv2.rectangle(vis, (vp.x, vp.y), (vp.x + vp.w - 1, vp.y + vp.h - 1), (255, 255, 0), 2)
    cv2.putText(vis, f"Viewport ({vp.x},{vp.y}) {vp.w}x{vp.h} scale={c_scale:.2f}x",
                (vp.x + 8, max(22, vp.y + 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    # 2) 己方手牌 ROI（黄色）
    hand_roi = config.data.get("roi", {}).get("hand_region_self")
    hand_cards = Counter()
    if hand_roi and hand_roi.get("w"):
        hr = engine._scale_roi_for_size(hand_roi, w, h, key="hand_region_self", vp=vp)
        cv2.rectangle(vis, (hr["x"], hr["y"]), (hr["x"] + hr["w"], hr["y"] + hr["h"]), (0, 220, 255), 2)
        hand_cards = engine.recognize_hand(frame)
        cv2.putText(vis, f"Hand: {sum(hand_cards.values())} cards",
                    (hr["x"] + 6, max(20, hr["y"] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)

    # 3) 5 个出牌池 ROI（绿色）
    pools = config.data.get("roi", {}).get("played_pools") or {}
    pool_res = {}
    for label, roi in pools.items():
        if not roi or not roi.get("w"):
            continue
        pr = engine._scale_roi_for_size(roi, w, h, key=label, vp=vp)
        cv2.rectangle(vis, (pr["x"], pr["y"]), (pr["x"] + pr["w"], pr["y"] + pr["h"]), (60, 230, 60), 2)
        cnt = engine.read_pool(frame, 0, 0, roi, label=label)
        pool_res[label] = dict(cnt)
        tag = f"{label}: " + (" ".join(f"{k}x{v}" for k, v in cnt.items()) if cnt else "empty")
        cv2.putText(vis, tag, (pr["x"] + 4, max(18, pr["y"] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 230, 60), 2)

    # 4) 阶段横幅中心 ROI（洋红）
    pd = config.data.get("phase_detector") or {}
    c_roi = pd.get("center_roi")
    phase = engine.classify_phase_frame(frame)
    if c_roi and c_roi.get("w"):
        cr = engine._scale_roi_for_size(c_roi, w, h, key="phase_center", vp=vp)
        cv2.rectangle(vis, (cr["x"], cr["y"]), (cr["x"] + cr["w"], cr["y"] + cr["h"]), (255, 80, 255), 2)
        cv2.putText(vis, f"Phase: {phase}", (cr["x"] + 4, max(18, cr["y"] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 80, 255), 2)

    ok, buf = cv2.imencode(".png", vis)
    if ok:
        buf.tofile(out_path)
    print(f"[布局预览] 来源: {src_desc}")
    print(f"[布局预览] 视口: ({vp.x},{vp.y}) {vp.w}x{vp.h}  卡牌缩放={c_scale:.2f}x  阶段={phase}")
    print(f"[布局预览] 手牌识别: {sum(hand_cards.values())} 张 -> {dict(hand_cards)}")
    print(f"[布局预览] 出牌池: {pool_res}")
    print(f"[布局预览] 预览图已保存: {os.path.abspath(out_path)}")


if __name__ == "__main__":
    import sys
    from .config import ConfigManager
    cfg = ConfigManager()
    if len(sys.argv) >= 2 and sys.argv[1] == "list":
        cmd_list()
    elif len(sys.argv) >= 2 and sys.argv[1] == "locate":
        cmd_locate(cfg)
    elif len(sys.argv) >= 2 and sys.argv[1] == "clients":
        cmd_clients(cfg)
    elif len(sys.argv) >= 2 and sys.argv[1] == "test":
        path = sys.argv[2] if len(sys.argv) > 2 else None
        if not path:
            print("用法: python -m app.vision_engine test <截图.png>")
            sys.exit(1)
        run_test(path, cfg)
    elif len(sys.argv) >= 2 and sys.argv[1] == "preview":
        out_p = sys.argv[2] if len(sys.argv) > 2 else "layout_preview.png"
        src_p = sys.argv[3] if len(sys.argv) > 3 else None
        cmd_preview(cfg, out_path=out_p, src_path=src_p)
    else:
        print("用法: python -m app.vision_engine list | clients | locate | test <截图.png> | preview [输出.png] [输入.png]")
