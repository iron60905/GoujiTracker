"""多客户端配置与窗口/渲染子窗口自动发现（微信小游戏 / 腾讯手游助手 / 雷电 / MuMu / 夜神 / 蓝叠 / scrcpy）。

核心机制：
  1. 顶层窗口定位（top_hwnd）：按客户端 Profile 的标题/类名关键词匹配，用于遮挡检测与主界面右侧停靠。
  2. 渲染子窗口定位（render_hwnd）：模拟器/手游助手的顶层窗口包含顶部标签栏与右侧工具栏，
     真正的安卓画面通常渲染在 Win32 子窗口中（如腾讯手游助手 AEngineRenderWindowClass、
     雷电 TheRender、MuMu nemuwin、夜神 ScreenBoardClassWindow）。
     通过 EnumChildWindows 锁定 render_hwnd 后，抓取客户区即为 0px 误差纯游戏画布。
  3. 布局预设（layout）与外部 JSON 覆盖（profiles/*.json）：
     不同客户端可共享或独立指定 ROI / 视口 / 飞牌布局，互不干扰。
"""
from __future__ import annotations

import ctypes
import json
import os
from ctypes import wintypes
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .paths import PROFILES_DIR


@dataclass
class ClientProfile:
    id: str
    name: str
    title_keywords: List[str] = field(default_factory=list)
    class_keywords: List[str] = field(default_factory=list)
    exclude_title_keywords: List[str] = field(default_factory=list)
    child_class_keywords: List[str] = field(default_factory=list)
    child_title_keywords: List[str] = field(default_factory=list)
    use_render_child: bool = False
    strip_top_bar: bool = True
    strip_black_bars: bool = True
    layout: str = "pc_wechat"   # "pc_wechat" | "android_app" | 自定义布局名
    priority: int = 50          # auto 模式下同分时的优先级（越高越优先）
    # 可选覆盖：若某客户端 ROI/视口/飞牌布局与默认不同，可在 profiles/<id>.json 中填写
    overrides: Dict = field(default_factory=dict)


@dataclass
class ClientWindowMatch:
    profile: ClientProfile
    top_hwnd: int
    render_hwnd: int
    title: str
    cls: str
    render_cls: str
    score: float


# 内置 Windows 客户端预设（按常见程度排序）
BUILTIN_PROFILES: List[ClientProfile] = [
    ClientProfile(
        id="wechat_mini",
        name="微信小游戏窗口",
        title_keywords=["多乐够级"],
        class_keywords=["Chrome_WidgetWin_0", "Chrome_WidgetWin_1"],
        exclude_title_keywords=["记牌器"],
        use_render_child=False,
        strip_top_bar=True,
        strip_black_bars=True,
        layout="pc_wechat",
        priority=100,
    ),
    ClientProfile(
        id="gameloop",
        name="腾讯手游助手",
        title_keywords=["腾讯手游助手", "GameLoop", "多乐够级"],
        class_keywords=["TXGuiFoundation", "AndroidEmulatorEx"],
        exclude_title_keywords=["记牌器", "游戏中心", "安装"],
        child_class_keywords=["AEngineRenderWindowClass", "RenderWindow", "subWin"],
        child_title_keywords=["AEngineRenderWindow", "TheRender"],
        use_render_child=True,
        strip_top_bar=False,
        strip_black_bars=True,
        layout="android_app",
        priority=90,
    ),
    ClientProfile(
        id="ldplayer",
        name="雷电模拟器",
        title_keywords=["雷电模拟器", "LDPlayer"],
        class_keywords=["LDPlayerMainFrame"],
        exclude_title_keywords=["多开器", "记牌器"],
        child_class_keywords=["RenderWindow", "TheRender"],
        child_title_keywords=["TheRender"],
        use_render_child=True,
        strip_top_bar=False,
        strip_black_bars=True,
        layout="android_app",
        priority=85,
    ),
    ClientProfile(
        id="mumu",
        name="MuMu 模拟器",
        title_keywords=["MuMu模拟器", "MuMu安卓设备", "MuMuPlayer", "MuMu"],
        class_keywords=["Qt5156QWindowIcon", "Qt6", "MuMuPlayer", "nemudisplay"],
        exclude_title_keywords=["多开器", "管理器", "记牌器"],
        child_class_keywords=["nemuwin", "Qt5156QWindowOwnDCIcon", "RenderWindow", "display"],
        child_title_keywords=["nemuwin", "MuMuNxDevice"],
        use_render_child=True,
        strip_top_bar=False,
        strip_black_bars=True,
        layout="android_app",
        priority=85,
    ),
    ClientProfile(
        id="nox",
        name="夜神模拟器",
        title_keywords=["夜神模拟器", "NoxPlayer"],
        class_keywords=["Qt5QWindowIcon"],
        exclude_title_keywords=["多开器", "记牌器"],
        child_class_keywords=["ScreenBoardClassWindow", "QWidgetClassWindow"],
        child_title_keywords=["ScreenBoardClassWindow"],
        use_render_child=True,
        strip_top_bar=False,
        strip_black_bars=True,
        layout="android_app",
        priority=80,
    ),
    ClientProfile(
        id="bluestacks",
        name="蓝叠模拟器",
        title_keywords=["BlueStacks", "蓝叠"],
        class_keywords=["Qt5154QWindowIcon", "Qt5152QWindowIcon", "WindowsForms"],
        exclude_title_keywords=["Multi-Instance", "多开", "记牌器"],
        child_class_keywords=["BlueStacksApp", "HD-Player", "RenderWindow"],
        child_title_keywords=["HD-Player", "BlueStacks Android Plugin"],
        use_render_child=True,
        strip_top_bar=False,
        strip_black_bars=True,
        layout="android_app",
        priority=75,
    ),
    ClientProfile(
        id="memu",
        name="逍遥模拟器",
        title_keywords=["逍遥模拟器", "MEmu"],
        class_keywords=["Qt5QWindowIcon", "MainWindowWindow"],
        exclude_title_keywords=["多开", "记牌器"],
        child_class_keywords=["RenderWindowWindow", "sub"],
        child_title_keywords=["RenderWindowWindow"],
        use_render_child=True,
        strip_top_bar=False,
        strip_black_bars=True,
        layout="android_app",
        priority=75,
    ),
    ClientProfile(
        id="scrcpy",
        name="手机投屏（scrcpy）",
        title_keywords=["scrcpy"],
        class_keywords=["SDL_app"],
        exclude_title_keywords=["记牌器"],
        use_render_child=False,
        strip_top_bar=False,
        strip_black_bars=True,
        layout="android_app",
        priority=70,
    ),
]


def load_layout_preset(layout_name: str, profiles_dir: str = PROFILES_DIR) -> Optional[dict]:
    """加载布局预设 JSON（如 profiles/android_app.json），不存在返回 None。"""
    if not layout_name:
        return None
    path = os.path.join(profiles_dir, f"{layout_name}.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict) and (raw.get("roi") or raw.get("roi_reference_size")):
            return raw
    except Exception as e:
        print(f"[客户端布局] 加载 {layout_name}.json 失败: {e}")
    return None


def load_profiles(profiles_dir: str = PROFILES_DIR) -> Dict[str, ClientProfile]:
    """加载内置 Profile，并合并 profiles/*.json 中的自定义/覆盖配置。"""
    profiles: Dict[str, ClientProfile] = {p.id: p for p in BUILTIN_PROFILES}
    if not os.path.isdir(profiles_dir):
        return profiles
    for fn in sorted(os.listdir(profiles_dir)):
        if not fn.lower().endswith(".json"):
            continue
        path = os.path.join(profiles_dir, fn)
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if not isinstance(raw, dict):
                continue
            # 纯布局文件（如 android_app.json，无窗口匹配关键词）不注册为客户端 Profile
            if not raw.get("title_keywords") and not raw.get("class_keywords") and raw.get("id") not in profiles:
                continue
            pid = str(raw.get("id") or os.path.splitext(fn)[0]).strip()
            if not pid:
                continue
            base = profiles.get(pid)
            if base is not None:
                profiles[pid] = ClientProfile(
                    id=pid,
                    name=str(raw.get("name", base.name)),
                    title_keywords=list(raw.get("title_keywords", base.title_keywords)),
                    class_keywords=list(raw.get("class_keywords", base.class_keywords)),
                    exclude_title_keywords=list(raw.get("exclude_title_keywords", base.exclude_title_keywords)),
                    child_class_keywords=list(raw.get("child_class_keywords", base.child_class_keywords)),
                    child_title_keywords=list(raw.get("child_title_keywords", base.child_title_keywords)),
                    use_render_child=bool(raw.get("use_render_child", base.use_render_child)),
                    strip_top_bar=bool(raw.get("strip_top_bar", base.strip_top_bar)),
                    strip_black_bars=bool(raw.get("strip_black_bars", base.strip_black_bars)),
                    layout=str(raw.get("layout", base.layout)),
                    priority=int(raw.get("priority", base.priority)),
                    overrides=dict(raw.get("overrides", base.overrides)),
                )
            else:
                profiles[pid] = ClientProfile(
                    id=pid,
                    name=str(raw.get("name", pid)),
                    title_keywords=list(raw.get("title_keywords", [])),
                    class_keywords=list(raw.get("class_keywords", [])),
                    exclude_title_keywords=list(raw.get("exclude_title_keywords", ["记牌器"])),
                    child_class_keywords=list(raw.get("child_class_keywords", [])),
                    child_title_keywords=list(raw.get("child_title_keywords", [])),
                    use_render_child=bool(raw.get("use_render_child", False)),
                    strip_top_bar=bool(raw.get("strip_top_bar", True)),
                    strip_black_bars=bool(raw.get("strip_black_bars", True)),
                    layout=str(raw.get("layout", "android_app")),
                    priority=int(raw.get("priority", 60)),
                    overrides=dict(raw.get("overrides", {})),
                )
        except Exception as e:
            print(f"[客户端配置] 加载 {fn} 失败: {e}")
    return profiles


def _get_client_rect_wh(hwnd: int) -> Tuple[int, int]:
    u = ctypes.windll.user32
    r = wintypes.RECT()
    if not u.GetClientRect(ctypes.c_void_p(hwnd), ctypes.byref(r)):
        return 0, 0
    return max(0, r.right - r.left), max(0, r.bottom - r.top)


def enum_child_windows(top_hwnd: int) -> List[Tuple[int, str, str, int, int]]:
    """枚举指定顶层窗口下所有可见子窗口，返回 [(hwnd, title, cls, w, h), ...]。"""
    u = ctypes.windll.user32
    u.IsWindowVisible.argtypes = [ctypes.c_void_p]
    u.IsWindowVisible.restype = wintypes.BOOL
    u.GetClassNameW.argtypes = [ctypes.c_void_p, wintypes.LPWSTR, ctypes.c_int]
    u.GetClassNameW.restype = ctypes.c_int
    u.GetWindowTextW.argtypes = [ctypes.c_void_p, wintypes.LPWSTR, ctypes.c_int]
    u.GetWindowTextW.restype = ctypes.c_int
    u.EnumChildWindows.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    u.EnumChildWindows.restype = wintypes.BOOL

    out: List[Tuple[int, str, str, int, int]] = []

    def _cb(hwnd, _lp):
        try:
            if not u.IsWindowVisible(hwnd):
                return True
            w, h = _get_client_rect_wh(hwnd)
            if w < 120 or h < 120:
                return True
            cbuf = ctypes.create_unicode_buffer(256)
            tbuf = ctypes.create_unicode_buffer(256)
            u.GetClassNameW(hwnd, cbuf, 256)
            u.GetWindowTextW(hwnd, tbuf, 256)
            out.append((int(hwnd), tbuf.value, cbuf.value, w, h))
        except Exception:
            pass
        return True

    PROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    try:
        u.EnumChildWindows(ctypes.c_void_p(top_hwnd), PROC(_cb), 0)
    except Exception:
        pass
    return out


def find_render_child(top_hwnd: int, profile: ClientProfile) -> Optional[Tuple[int, str]]:
    """为模拟器/手游助手顶层窗口查找内部游戏画面渲染子窗口，返回 (render_hwnd, cls) 或 None。"""
    if not profile.use_render_child:
        return None
    top_w, top_h = _get_client_rect_wh(top_hwnd)
    if top_w <= 0 or top_h <= 0:
        return None
    top_area = float(top_w * top_h)

    children = enum_child_windows(top_hwnd)
    if not children:
        return None

    cls_kws = [k.lower() for k in profile.child_class_keywords if k]
    title_kws = [k.lower() for k in profile.child_title_keywords if k]

    best = None
    best_score = -1.0
    for ch_hwnd, ch_title, ch_cls, cw, ch in children:
        area_ratio = (cw * ch) / top_area
        # 过滤太小的工具栏/按钮子窗口，且排除与顶层完全同尺寸的外壳容器
        if area_ratio < 0.35:
            continue
        cl = ch_cls.lower()
        tl = ch_title.lower()
        cls_hit = any(k in cl for k in cls_kws)
        title_hit = any(k in tl for k in title_kws)
        # 必须命中特征类名/标题，或者明显小于顶层（说明已剥离外框工具栏）且占主体面积
        is_inner_surface = (cw < top_w - 4 or ch < top_h - 4) and area_ratio >= 0.55
        if not (cls_hit or title_hit or is_inner_surface):
            continue
        score = (100.0 if cls_hit else 0.0) + (50.0 if title_hit else 0.0) + area_ratio * 20.0
        # 若有多个命中（例如嵌套容器与最内层渲染控件），优先更紧凑的内层渲染窗口
        if cw < top_w - 4 or ch < top_h - 4:
            score += 10.0
        if score > best_score:
            best_score = score
            best = (ch_hwnd, ch_cls)
    return best


def match_client_windows(
    visible_windows: List[Tuple[int, str, str]],
    profiles: Dict[str, ClientProfile],
    selected_id: str = "auto",
    self_pid: Optional[int] = None,
    pid_fn=None,
    rect_fn=None,
    legacy_title_kw: str = "",
    legacy_class_kw: str = "",
) -> List[ClientWindowMatch]:
    """在可见顶层窗口列表中匹配所有候选游戏客户端，按匹配分降序返回。"""
    sel = (selected_id or "auto").strip().lower()
    if sel != "auto" and sel in profiles:
        target_profiles = [profiles[sel]]
    else:
        target_profiles = list(profiles.values())

    bad_classes = {"sunawtframe", "consolewindowclass", "cascadia_hosting_window_class"}
    matches: List[ClientWindowMatch] = []

    for hwnd, title, cls in visible_windows:
        if self_pid is not None and pid_fn is not None:
            try:
                if pid_fn(hwnd) == self_pid:
                    continue
            except Exception:
                pass
        tl = (title or "").strip().lower()
        cl = (cls or "").strip().lower()
        if not tl or cl in bad_classes or "记牌器" in tl:
            continue

        for prof in target_profiles:
            if any(ex.lower() in tl for ex in prof.exclude_title_keywords if ex):
                continue
            t_kws = [k.lower() for k in prof.title_keywords if k]
            c_kws = [k.lower() for k in prof.class_keywords if k]

            # 兼容用户手工修改 config.json 的 window_title_contains
            if prof.id == "wechat_mini" and legacy_title_kw:
                lt = legacy_title_kw.lower()
                if lt not in t_kws:
                    t_kws.append(lt)
                if legacy_class_kw and legacy_class_kw.lower() not in c_kws:
                    c_kws.append(legacy_class_kw.lower())

            title_hit = any(k in tl for k in t_kws) if t_kws else False
            cls_hit = any(k in cl for k in c_kws) if c_kws else False

            if not title_hit:
                continue
            # 若配置了类名列表且未命中，仅对精确/前缀标题或 wechat_mini 回退放行，避免误中浏览器网页
            if c_kws and not cls_hit:
                if prof.id != "wechat_mini":
                    # 模拟器若类名升级变化，只要标题明确命中模拟器名也降分放行
                    if not any(k in tl for k in t_kws if k != "多乐够级"):
                        continue

            score = float(prof.priority)
            if any(tl == k for k in t_kws):
                score += 60.0
            elif any(tl.startswith(k) for k in t_kws):
                score += 25.0
            if cls_hit:
                score += 30.0
            if "多乐够级" in tl:
                score += 40.0

            render_hwnd = hwnd
            render_cls = cls
            if prof.use_render_child:
                ch = find_render_child(hwnd, prof)
                if ch is not None:
                    render_hwnd, render_cls = ch
                    # 明确命中渲染子窗特征类名（如 nemuwin / TheRender / AEngineRenderWindowClass）
                    # 时大幅加分，确保优先选中真正的安卓游戏设备窗而非模拟器启动器/大厅壳窗
                    r_cl = render_cls.lower()
                    if any(k.lower() in r_cl for k in prof.child_class_keywords if k):
                        score += 60.0
                    else:
                        score += 15.0

            if rect_fn is not None:
                try:
                    _x, _y, w, h = rect_fn(render_hwnd)
                    if w < 240 or h < 180:
                        continue
                    score += min(w * h, 4_000_000) / 4_000_000.0 * 10.0
                except Exception:
                    pass

            matches.append(ClientWindowMatch(
                profile=prof,
                top_hwnd=int(hwnd),
                render_hwnd=int(render_hwnd),
                title=title,
                cls=cls,
                render_cls=render_cls,
                score=score,
            ))

    # 同一 top_hwnd 只保留最高分的 Profile
    by_hwnd: Dict[int, ClientWindowMatch] = {}
    for m in matches:
        prev = by_hwnd.get(m.top_hwnd)
        if prev is None or m.score > prev.score:
            by_hwnd[m.top_hwnd] = m
    return sorted(by_hwnd.values(), key=lambda m: m.score, reverse=True)
