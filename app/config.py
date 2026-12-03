"""配置管理：加载/保存 config.json，定义牌型主键、显示名、初始牌池与界面常量。

底层逻辑统一使用 CARD_KEYS 作为牌型主键（固定，勿改动），
最上层 UI 通过 display_names 控制显示（当前为直接显示牌型本身，不做黑话翻译）。
"""
import copy
import json
import os
import shutil

from .paths import BUNDLED_CONFIG_PATH, CONFIG_PATH

# 底层逻辑使用的牌型主键（固定顺序即默认面板行顺序）
CARD_KEYS = [
    "鹰", "大王", "小王", "2", "A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3",
]

# UI 直接显示牌型本身，不做黑话翻译（主播 2026-08-03 决定：面板直接显示 A/K/Q/J 等）
DEFAULT_DISPLAY_NAMES = {key: key for key in CARD_KEYS}

# 面板行顺序（自上而下，鹰最大排最顶）
DEFAULT_ROW_ORDER = [
    "鹰", "大王", "小王", "2", "A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3",
]


def default_initial_deck(mode: str = "带鹰") -> dict:
    """牌堆 = 6 副牌。带鹰 312 张（每人 52）；无鹰去掉 6 张鹰 = 306 张（每人 51）。

    每副牌：3 1、大王 1、小王 1，其余 12 种点数（2~A）各 4 张；带鹰另加 鹰 1，每副 52 张。
    已与主播核对（2026-08-03）：6 复牌，3 和鹰每副各一张，其余每副四张；无鹰 = 去掉 6 张鹰。
    """
    single = ("大王", "小王", "3")  # 每副 1 张 → 共 6 张
    deck = {key: 24 for key in CARD_KEYS if key not in single and key != "鹰"}
    for key in single:
        deck[key] = 6
    if mode == "带鹰":
        deck["鹰"] = 6
    return deck


def _merge(base: dict, override: dict) -> dict:
    """浅合并：以 override 覆盖 base，缺失键保留 base 默认值。"""
    out = dict(base)
    out.update(override)
    return out


DEFAULT_CONFIG = {
    "mode": "带鹰",                    # 模式：带鹰 / 无鹰（决定牌堆是否包含鹰牌）
    "player_labels": ["己", "上家", "下家", "对门", "上联邦", "下联邦"],
    "display_names": DEFAULT_DISPLAY_NAMES,
    "row_order": DEFAULT_ROW_ORDER,
    # 座位六角花图标：玩家 → 花瓣文件名（去掉 .png）。方向反了改这里即可，
    # 无需重画素材。默认按够级六边形布局：己=下、对门=上、上家=左下、
    # 下家=右下、上联邦=左上、下联邦=右上。
    "seat_icons": {
        "己": "seat_bottom",
        "上家": "seat_lower_left",
        "下家": "seat_lower_right",
        "对门": "seat_top",
        "上联邦": "seat_upper_left",
        "下联邦": "seat_upper_right",
    },
    "initial_deck": default_initial_deck(),
    # 屏幕 ROI（第二阶段视觉引擎使用；坐标留空，接入时再填）
    "roi": {
        "game_region": {"x": 0, "y": 0, "w": 0, "h": 0},       # 游戏窗口整体区域
        "hand_region_self": {"x": 0, "y": 0, "w": 0, "h": 0},  # 己方手牌两排区域
        "played_pools": {},                                     # 6 个出牌池区域，按 player_labels 键
    },
    "roi_reference_size": {"w": 0, "h": 0},  # ROI 标定时的游戏客户区尺寸；非 0 时按当前窗口缩放 ROI
    "roi_reference_viewport": {"x": 0, "y": 0, "w": 0, "h": 0},  # 标定时的纯游戏画布区域（剥离标题栏/黑边）
    "hotkeys": {"reset": "F5", "lock": "F6", "sample": "F8", "record": "F9"},
    "poll_interval_ms": 500,          # 视觉轮询间隔（出牌阶段读取 5 个对手出牌池的频率）
    # YOLO 池子识别：accurate 加载 models/*.onnx（640 输入，精度优先）；
    # balanced 优先加载 models/*_balanced.onnx（416 输入，速度/精度折中）；
    # fast 优先加载 models/*_fast.onnx（320 输入，速度优先但会牺牲小牌角精度）。
    # pool_yolo_model：auto 优先用 pool16 单模型；pool15 走旧的 15 类 + 鹰通道。
    "pool_yolo_model": "auto",
    "pool_yolo_variant": "balanced",
    # 级联（仅 pool16）：fast(320) 一线快模型，命中 大王/小王/鹰 或任一框置信度
    # < cascade_conf 或"有字形读空"时，用 fallback_variant(默认 balanced=416) 复读。
    "pool_yolo_cascade": True,
    "pool_yolo_fallback_variant": "balanced",
    "pool_yolo_cascade_conf": 0.5,
    "pool_yolo_cascade_classes": ["大王", "小王", "鹰"],
    # 流式池子调度：抓取与识别解耦（抓取线程固定节奏抓图入队，识别线程异步消化）。
    # enabled=false 回退旧的同步轮询循环（poll_interval_ms 路径），便于实盘 A/B。
    # interval_ms：窗口命中时的抓取节奏；fallback_interval_ms：窗口丢失全屏回退节奏。
    # stable_hits：同一画面连续 N 帧不变后复读一次（提交侧需 2 次相同读数）。
    # unconfirmed_retry_s：可疑/未确认状态的限流重试间隔。
    "pool_stream": {
        "enabled": True,
        "interval_ms": 70,
        "fallback_interval_ms": 150,
        "stable_hits": 2,
        "unconfirmed_retry_s": 1.0,
        "debug": False,
    },
    # ONNX Runtime 后台推理线程数。限制为 2 可避免识别线程吃满 CPU 导致 Tk/UI 假死；
    # 设为 0 表示使用 onnxruntime 默认线程策略。
    "pool_yolo_threads": 2,
    # 鹰识别模式：template=轻量彩色模板（默认，避免红牌池触发第二个 ONNX）；
    # onnx=加载 models/eagle.onnx；off=跳过鹰识别。
    "pool_eagle_mode": "template",
    # 池子缩略图缓存容差。实盘轻微闪烁/抗锯齿变化不重复推理，真实出牌变化通常远高于 4。
    "pool_cache_tol": 4.0,
    # 实盘先对 5 个池子做轻量变化检测；变化画面连续稳定 N 帧后才运行 YOLO。
    # 每轮限制推理池数，避免全桌动画造成 CPU 尖峰；0 表示不限。
    "pool_visual_stable_polls": 2,
    "pool_max_infers_per_poll": 1,
    "pool_debug": False,
    "lock_wait_s": 0,                 # 锁定开局：等待【发牌中】横幅最大秒数（0 表示持续扫描不超时，手动点【停止】退出）
    "lock_clear_wait_s": 20,          # 锁定开局：检测到横幅后，等待买3/进贡结束（牌型稳定）的最大秒数
    "lock_hand_fallback": True,       # 横幅漏检应急兜底：手牌稳定可见时直接锁定（多阶段玩法可关）
    # 录屏（实盘整帧录 mp4，供 replay.py 离线回测）
    "recorder": {
        "fps": 10,                    # 录制帧率（够级动画够用；越高文件越大）
        "out_dir": "recordings",      # 输出目录（相对项目根目录）
    },
    # 训练素材采集：F8/按钮把当前 5 个出牌池 ROI 直接保存为 PNG，供 YOLO 数据集构建。
    "training_samples": {
        "out_dir": "training_samples/pools",
    },
    # 规则层（回合建模 + 出牌日志）：enabled=false 只留去抖不做压牌校验；
    # auto_correct=false（默认）：违规标红挂起，人工在出牌日志面板裁决
    #   （确认/修改/删除/插入，修正后日志重放统一重算）；
    # auto_correct=true：旧行为，违规直接自动回滚。
    # auto_reprobe=true（默认）：标红前先重抓该池 + 640 精确模型复读自动修正，
    #   复读为空判定幻影丢弃、仍压不住才标红等人工。
    # stable_polls 为去抖需连续稳定的轮询次数
    "rule_engine": {
        "enabled": True,
        "auto_correct": False,
        "auto_reprobe": True,
        "stable_polls": 2,
    },
    # 阶段门控（买3买4/进贡处理）：识别中央横幅，在【发牌中】【等待买3买4】等
    # 深色横幅期间暂停出牌池识别，避免买/送牌的动画被误判成出牌；横幅结束恢复识别。
    # 本录屏实测：两个阶段横幅都是深色（mean<dark_max_mean）；亮色横幅与阶段无关、
    # 且与真出牌重叠，绝不可门控，否则漏牌。
    "phase_detector": {
        "enabled": True,
        "center_roi": {"x": 760, "y": 425, "w": 420, "h": 90},  # 中央横幅检测区（参考 1964x1232 下标定）
        "std_threshold": 25.0,    # 区域 std > 此值 = 有横幅；否则无横幅（出牌/静态桌面）
        "dark_max_mean": 110.0,   # mean < 此值 = 深色横幅（发牌中/等待买3买4/进贡）
        "bright_max_mean": 240.0, # mean >= 此值 = 白屏过渡（忽略）
        "gate_on": ["dark"],      # 触发门控的横幅类型；只含 dark，亮色横幅不门控
        "gate_enter_polls": 2,    # 进入门控需连续 N 次命中门控横幅（防 1 帧杂音）
        "gate_exit_polls": 5,     # 退出门控需连续 N 次"无横幅出牌"帧（跨过发牌中→等待买3买4之间 ~200ms 空隙）
    },
    # 买3/买4/进贡飞牌追踪（开局门控期内以高帧率缓存桌面帧，横幅结束后异步反推
    # 每张飞牌的来源与去向，自动修正 6 人初始手牌总数 initial_total）。
    "transfer_tracker": {
        "enabled": True,
        "fps": 20,                # 门控期内缓存采样帧率（默认 20fps，每 50ms 一帧）
        "max_buffer_s": 22.0,     # 最多保留最近 N 秒的门控帧（覆盖买3+买4+进贡完整 12~18s 流程）
        "work_width": 960,        # 检测缩放宽度（提速 4~5 倍且保持高精度）
        "ref_size": {"w": 1992, "h": 1256},
        "card_size": {"w": 95, "h": 128},
        "hand_top_y": 890,
        "seats": {
            "己":     {"launch": [996, 940],  "land": [250, 1180]},
            "上家":   {"launch": [145, 680],  "land": [295, 745]},
            "上联邦": {"launch": [145, 345],  "land": [295, 405]},
            "对门":   {"launch": [996, 165],  "land": [1155, 225]},
            "下联邦": {"launch": [1848, 345], "land": [1695, 405]},
            "下家":   {"launch": [1848, 680], "land": [1695, 745]},
        },
    },
    "ui_scale": 0,                    # 界面缩放系数：0=自动按系统显示缩放（200% 屏=2.0）；可设 1.5/2.0 等手动覆盖
    "ui_topmost": False,              # 主窗口默认置顶（会遮挡游戏/污染相位区抓屏，默认关；F7 运行时切换）
    "ui_dock_right": True,            # 启动时自动停靠到游戏窗口右侧（屏幕放得下时）
    # 游戏客户端预设：auto 自动识别（微信小游戏 / 腾讯手游助手 / 雷电 / MuMu / 夜神 / 蓝叠 / scrcpy），
    # 也可手工指定 profile id（如 "wechat_mini" / "gameloop" / "ldplayer" / "mumu"）
    "client_profile": "auto",
    # 画面抓取模式：auto 优先后台窗口直抓（DWM PrintWindow，彻底免疫遮挡，不支持时自动回退 mss）；
    # 可设 "printwindow" 强制后台抓图，或 "mss" 使用传统屏幕抓图。
    "capture_mode": "auto",
    # 游戏窗口在屏幕上的位置（视觉引擎用）
    "window_title_contains": "",      # 目标窗口标题关键词，用于自动定位窗口；留空则用 screen_origin
    "window_class_contains": "",      # 可选类名过滤（如 Chrome_WidgetWin_0），与标题同时命中更精确
    "screen_origin": {"x": 0, "y": 0},  # 窗口左上角在屏幕上的像素坐标（自动定位失败时使用）
}


class ConfigManager:
    """config.json 的读写封装。首次运行自动生成默认配置文件。"""

    def __init__(self, path: str = CONFIG_PATH):
        self.path = path
        self.data = self.load()

    def load(self) -> dict:
        if not os.path.exists(self.path):
            # 安装版首次运行：若安装目录自带已标定的 config.json，则先复制到用户数据目录
            if (self.path == CONFIG_PATH
                    and os.path.abspath(BUNDLED_CONFIG_PATH) != os.path.abspath(self.path)
                    and os.path.exists(BUNDLED_CONFIG_PATH)):
                parent = os.path.dirname(os.path.abspath(self.path))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                shutil.copy2(BUNDLED_CONFIG_PATH, self.path)
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            # 与默认值合并，兼容旧配置文件缺字段的情况
            merged = _merge(DEFAULT_CONFIG, raw)
            mode = merged.get("mode", DEFAULT_CONFIG["mode"])
            merged["display_names"] = _merge(DEFAULT_DISPLAY_NAMES,
                                             raw.get("display_names", {}))
            merged["row_order"] = raw.get("row_order") or [
                k for k in DEFAULT_ROW_ORDER
                if not (mode == "无鹰" and k == "鹰")
            ]
            merged["initial_deck"] = _merge(default_initial_deck(mode),
                                            raw.get("initial_deck", {}))
            return merged
        self.save(copy.deepcopy(DEFAULT_CONFIG))
        return copy.deepcopy(DEFAULT_CONFIG)

    def save(self, data: dict = None) -> None:
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data or self.data, f, ensure_ascii=False, indent=2)

    # ---- 便捷访问器 ----
    @property
    def mode(self) -> str:
        return self.data.get("mode", DEFAULT_CONFIG["mode"])

    @property
    def player_labels(self) -> list:
        return list(self.data.get("player_labels", DEFAULT_CONFIG["player_labels"]))

    @property
    def display_names(self) -> dict:
        return dict(self.data.get("display_names", DEFAULT_DISPLAY_NAMES))

    @property
    def row_order(self) -> list:
        return list(self.data.get("row_order", DEFAULT_ROW_ORDER))

    @property
    def initial_deck(self) -> dict:
        return dict(self.data.get("initial_deck", default_initial_deck()))

    @property
    def hotkeys(self) -> dict:
        return dict(self.data.get("hotkeys", DEFAULT_CONFIG["hotkeys"]))
