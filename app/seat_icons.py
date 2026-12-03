"""座位六角花图标加载（app/assets/seat_icons/png32）。

每个玩家对应一个"高亮花瓣方向"的六角花。花瓣↔座位的映射可在 config.json
的 seat_icons 里覆盖（改文件名即可翻转方向，无需重画素材）。

默认（够级六边形布局）：己=下、对门=上、上家=左下、下家=右下、
上联邦=左上、下联邦=右上。
"""
import json
import os
import tkinter as tk

from .paths import CONFIG_PATH, SEAT_ICONS_DIR

_DIR = SEAT_ICONS_DIR
_CONFIG_PATH = CONFIG_PATH

# 默认花瓣映射（文件名去掉 .png）
DEFAULT_SEATS = {
    "己": "seat_bottom",
    "上家": "seat_lower_left",
    "下家": "seat_lower_right",
    "对门": "seat_top",
    "上联邦": "seat_upper_left",
    "下联邦": "seat_upper_right",
}

_cache = {}


def _config_mapping():
    try:
        with open(_CONFIG_PATH, encoding="utf-8") as f:
            return json.load(f).get("seat_icons", {}) or {}
    except Exception:
        return {}


def _load(fname):
    path = os.path.join(_DIR, fname)
    try:
        return tk.PhotoImage(file=path)
    except Exception as e:
        print(f"[座位图标] 加载失败 {fname}: {e}")
        return tk.PhotoImage(width=1, height=1)   # 空图占位


def get(label):
    """返回该玩家的 32px PhotoImage；未知标签回退 neutral。"""
    if label not in _cache:
        base = (_config_mapping().get(label)
                or DEFAULT_SEATS.get(label, "seat_neutral"))
        _cache[label] = _load(base + ".png")
    return _cache[label]


def neutral():
    if "__neutral__" not in _cache:
        _cache["__neutral__"] = _load("seat_neutral.png")
    return _cache["__neutral__"]
