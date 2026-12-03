"""内容视口检测与多分辨率/多比例统一坐标映射（分辨率无关核心层）。

职责：
  1. 自动剥离游戏窗口客户区内的非游戏边栏：
     - 微信小游戏顶部白/深色标题栏（随系统 DPI 缩放，不随游戏画布等比缩放）
     - 全屏/异形比例窗口产生的上下/左右纯黑边（letterbox / pillarbox）
     返回纯游戏画布矩形 (vx, vy, vw, vh)（相对窗口客户区左上角）。
  2. 提供参考坐标系 → 当前内容视口的等比 + 锚点映射：
     - 相同宽高比：线性映射；
     - 更宽画布（16:9 / 21:9 等）：按高度等比缩放（FIXED_HEIGHT），左/右/居中锚定；
     - 更窄画布（4:3 / 窄窗等）：按宽度等比缩放（FIXED_WIDTH），上/下/居中锚定；
     保证所有 ROI 与牌面始终保持统一等比缩放因子 card_scale = min(sx, sy)，
     彻底避免非等比拉伸导致的牌角畸变和 ROI 漂移。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


# 默认各 ROI 区域的锚点策略（适配六人桌 Cocos/Laya 布局）
DEFAULT_ROI_ANCHORS: Dict[str, Tuple[str, str]] = {
    # (水平锚点: left/center/right, 垂直锚点: top/center/bottom)
    "hand_region_self": ("center", "bottom"),
    "phase_center": ("center", "center"),
    "上家": ("left", "center"),
    "上联邦": ("left", "center"),
    "下家": ("right", "center"),
    "下联邦": ("right", "center"),
    "对门": ("center", "top"),
    "己": ("center", "bottom"),
}


@dataclass(frozen=True)
class Viewport:
    """窗口客户区内的纯游戏画布矩形。"""
    x: int
    y: int
    w: int
    h: int
    win_w: int
    win_h: int

    @property
    def aspect(self) -> float:
        return self.w / float(max(1, self.h))

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


def _is_chrome_row(row_bgr: np.ndarray) -> Tuple[bool, str]:
    """判定单行像素是否为无彩色窗口标题栏（亮白或深灰）。

    返回 (is_chrome, tone)，tone 为 'light' | 'dark' | ''。
    游戏绿桌具有明显绿色色差（G > R/B），不会误判为无彩色标题栏。
    """
    b = row_bgr[:, 0].astype(np.int16)
    g = row_bgr[:, 1].astype(np.int16)
    r = row_bgr[:, 2].astype(np.int16)
    chroma = np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)
    achromatic_ratio = float((chroma <= 22).mean())
    if achromatic_ratio < 0.85:
        return False, ""
    med = float(np.median(g))
    if med >= 210.0:
        return True, "light"
    if 16.0 <= med <= 62.0:
        # 深色标题栏是深灰（如 #202020~#3C3C3C），不含纯黑 letterbox（med < 16 留给
        # _strip_black_bars 做上下对称黑边剥离，避免先吃掉上黑边导致下黑边无法对称剥离）
        if float(np.std(g)) <= 22.0:
            return True, "dark"
    return False, ""


def _detect_top_bar(bgr: np.ndarray, max_top_ratio: float = 0.18) -> int:
    """检测微信小游戏等顶部内置标题栏高度（像素）。无标题栏返回 0。"""
    h, w = bgr.shape[:2]
    if h < 120 or w < 120:
        return 0
    max_bar = min(int(h * max_top_ratio), 220)
    if max_bar < 16:
        return 0

    # 取中间 60% 宽度，避开左右角标按钮干扰
    x0 = int(w * 0.20)
    x1 = max(x0 + 20, int(w * 0.80))
    strip = bgr[:max_bar + 16, x0:x1]

    # 若整幅画面本身就是纯白/纯黑过渡屏，不做剥离
    sample_gray = cv2.cvtColor(bgr[::max(1, h // 40), ::max(1, w // 40)], cv2.COLOR_BGR2GRAY)
    if float(sample_gray.mean()) > 235.0 or float(sample_gray.mean()) < 15.0:
        return 0

    # 跳过顶部 0~4px 窗口灰边（Windows/微信小游戏常见 1~2px 灰边框）
    start_y = -1
    first_tone = ""
    for sy in range(min(5, max_bar)):
        ok, tone = _is_chrome_row(strip[sy])
        if ok:
            start_y = sy
            first_tone = tone
            break
    if start_y < 0:
        return 0

    bar_h = start_y
    for y in range(start_y, max_bar):
        ok, tone = _is_chrome_row(strip[y])
        if ok and tone == first_tone:
            bar_h = y + 1
        else:
            break

    if bar_h - start_y < 18:
        return 0

    # 跳过标题栏底部 1~3px 分隔黑线/灰线
    content_y = bar_h
    for sep in range(3):
        if content_y >= h:
            break
        row_g = strip[content_y, :, 1].astype(np.float32)
        if float(row_g.mean()) < 25.0 or (first_tone == "light" and float(row_g.mean()) > 210.0):
            content_y += 1
        else:
            break

    # 校验标题栏下方确实是不同的游戏内容（而非整屏纯色）
    if content_y + 10 >= strip.shape[0]:
        return 0
    below = strip[content_y:content_y + 10]
    above_med = float(np.median(strip[:bar_h, :, 1]))
    below_med = float(np.median(below[:, :, 1]))
    if abs(above_med - below_med) < 12.0:
        # 若亮度相近，则检查下方是否出现明显彩色（如绿桌）
        bb, bg, br = below[:, :, 0].astype(np.int16), below[:, :, 1].astype(np.int16), below[:, :, 2].astype(np.int16)
        below_chroma = float((np.maximum(np.maximum(bb, bg), br) - np.minimum(np.minimum(bb, bg), br)).mean())
        if below_chroma < 12.0:
            return 0

    return content_y


def _strip_black_bars(bgr: np.ndarray, vx: int, vy: int, vw: int, vh: int,
                      max_ratio: float = 0.28) -> Tuple[int, int, int, int]:
    """剥离纯黑 letterbox / pillarbox 黑边。"""
    sub = bgr[vy:vy + vh, vx:vx + vw]
    if sub.size == 0 or vw < 120 or vh < 120:
        return vx, vy, vw, vh
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)

    # 全屏黑屏过渡时不剥离
    if float(gray.mean()) < 14.0:
        return vx, vy, vw, vh

    max_x = int(vw * max_ratio)
    max_y = int(vh * max_ratio)

    def _is_black_line(arr: np.ndarray) -> bool:
        return float(arr.mean()) < 10.0 and float(np.percentile(arr, 95)) < 22.0

    left = 0
    while left < max_x and _is_black_line(gray[:, left]):
        left += 1
    right = 0
    while right < max_x and _is_black_line(gray[:, vw - 1 - right]):
        right += 1
    top = 0
    while top < max_y and _is_black_line(gray[top, :]):
        top += 1
    bottom = 0
    while bottom < max_y and _is_black_line(gray[vh - 1 - bottom, :]):
        bottom += 1

    # 仅在确实检测到有效黑边（>=4px）时才裁剪，避免误伤 1~2px 暗阴影
    if left < 4:
        left = 0
    if right < 4:
        right = 0
    if top < 4:
        top = 0
    if bottom < 4:
        bottom = 0

    # 真正的 letterbox / pillarbox 黑边必然左右对称或上下对称；
    # 拖拽窗口过程中 Chromium 尚未重绘完新区域会产生单边/不对称黑区，绝不能当成黑边裁剪。
    tol_x = max(12, int(vw * 0.02))
    tol_y = max(12, int(vh * 0.02))
    if (left > 0 or right > 0) and abs(left - right) > tol_x:
        left = right = 0
    if (top > 0 or bottom > 0) and abs(top - bottom) > tol_y:
        top = bottom = 0

    nw = vw - left - right
    nh = vh - top - bottom
    if nw < vw * 0.5 or nh < vh * 0.5:
        return vx, vy, vw, vh
    return vx + left, vy + top, nw, nh


def detect_content_viewport(frame_bgr: np.ndarray,
                            strip_top_bar: bool = True,
                            strip_black_bars: bool = True) -> Viewport:
    """从窗口客户区帧中自动检测纯游戏画布视口。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return Viewport(0, 0, 0, 0, 0, 0)
    h, w = frame_bgr.shape[:2]
    vx, vy, vw, vh = 0, 0, w, h
    if strip_top_bar:
        bar_h = _detect_top_bar(frame_bgr)
        if 0 < bar_h < h - 80:
            vy = bar_h
            vh = h - bar_h
    if strip_black_bars:
        vx, vy, vw, vh = _strip_black_bars(frame_bgr, vx, vy, vw, vh)
    return Viewport(vx, vy, vw, vh, w, h)


class ViewportMapper:
    """将参考坐标系下的 ROI/坐标点映射到任意分辨率与宽高比的内容视口。"""

    def __init__(
        self,
        ref_win_w: int,
        ref_win_h: int,
        ref_viewport: Optional[Tuple[int, int, int, int]] = None,
        anchor_mode: str = "auto",
    ):
        self.ref_win_w = int(ref_win_w or 0)
        self.ref_win_h = int(ref_win_h or 0)
        if ref_viewport and ref_viewport[2] > 0 and ref_viewport[3] > 0:
            self.ref_vx, self.ref_vy, self.ref_vw, self.ref_vh = [int(v) for v in ref_viewport]
        else:
            self.ref_vx, self.ref_vy = 0, 0
            self.ref_vw, self.ref_vh = self.ref_win_w, self.ref_win_h
        self.anchor_mode = anchor_mode  # "auto" | "stretch"

    @property
    def valid(self) -> bool:
        return self.ref_vw > 0 and self.ref_vh > 0

    def card_scale(self, vp: Viewport) -> float:
        """当前内容视口相对于参考画布的统一卡牌缩放系数。"""
        if not self.valid or vp.w <= 0 or vp.h <= 0:
            return 1.0
        sx = vp.w / float(self.ref_vw)
        sy = vp.h / float(self.ref_vh)
        return min(sx, sy)

    def map_roi(self, roi: dict, vp: Viewport, key: Optional[str] = None,
                anchor: Optional[Tuple[str, str]] = None) -> dict:
        """将参考窗口坐标下的 ROI 映射到当前窗口客户区坐标。"""
        r = {k: int(round(roi.get(k, 0))) for k in ("x", "y", "w", "h")}
        if not self.valid or vp.w <= 0 or vp.h <= 0:
            return r

        # 转换到参考画布相对坐标
        rx = float(r["x"] - self.ref_vx)
        ry = float(r["y"] - self.ref_vy)
        rw = float(r["w"])
        rh = float(r["h"])

        sx = vp.w / float(self.ref_vw)
        sy = vp.h / float(self.ref_vh)
        if not (0.2 <= sx <= 4.0 and 0.2 <= sy <= 4.0):
            return r

        ar_ratio = sx / sy
        use_anchor = (self.anchor_mode != "stretch" and abs(ar_ratio - 1.0) > 0.03)
        h_anchor, v_anchor = anchor or DEFAULT_ROI_ANCHORS.get(key or "", ("center", "center"))

        if not use_anchor:
            nx = vp.x + rx * sx
            ny = vp.y + ry * sy
            nw = rw * sx
            nh = rh * sy
        elif ar_ratio > 1.0:
            # 视口比参考画布更宽：按高度等比缩放（FIXED_HEIGHT），水平按锚点分配额外空间
            s = sy
            nw = rw * s
            nh = rh * s
            ny = vp.y + ry * s
            if h_anchor == "left":
                nx = vp.x + rx * s
            elif h_anchor == "right":
                right_margin = self.ref_vw - (rx + rw)
                nx = vp.x + vp.w - (right_margin + rw) * s
            else:
                cx_off = (rx + rw * 0.5) - self.ref_vw * 0.5
                nx = vp.x + vp.w * 0.5 + cx_off * s - nw * 0.5
        else:
            # 视口比参考画布更窄/更高：按宽度等比缩放（FIXED_WIDTH），垂直按锚点分配额外空间
            s = sx
            nw = rw * s
            nh = rh * s
            nx = vp.x + rx * s
            if v_anchor == "top":
                ny = vp.y + ry * s
            elif v_anchor == "bottom":
                bot_margin = self.ref_vh - (ry + rh)
                ny = vp.y + vp.h - (bot_margin + rh) * s
            else:
                cy_off = (ry + rh * 0.5) - self.ref_vh * 0.5
                ny = vp.y + vp.h * 0.5 + cy_off * s - nh * 0.5

        return {
            "x": int(round(nx)),
            "y": int(round(ny)),
            "w": max(1, int(round(nw))),
            "h": max(1, int(round(nh))),
        }

    def map_point(self, px: float, py: float, vp: Viewport,
                  key: Optional[str] = None,
                  anchor: Optional[Tuple[str, str]] = None) -> Tuple[float, float]:
        """将参考窗口坐标下的单个点映射到当前窗口客户区坐标。"""
        if not self.valid or vp.w <= 0 or vp.h <= 0:
            return float(px), float(py)

        rx = float(px - self.ref_vx)
        ry = float(py - self.ref_vy)
        sx = vp.w / float(self.ref_vw)
        sy = vp.h / float(self.ref_vh)
        ar_ratio = sx / sy
        use_anchor = (self.anchor_mode != "stretch" and abs(ar_ratio - 1.0) > 0.03)
        h_anchor, v_anchor = anchor or DEFAULT_ROI_ANCHORS.get(key or "", ("center", "center"))

        if not use_anchor:
            return vp.x + rx * sx, vp.y + ry * sy
        if ar_ratio > 1.0:
            s = sy
            ny = vp.y + ry * s
            if h_anchor == "left":
                nx = vp.x + rx * s
            elif h_anchor == "right":
                nx = vp.x + vp.w - (self.ref_vw - rx) * s
            else:
                nx = vp.x + vp.w * 0.5 + (rx - self.ref_vw * 0.5) * s
            return nx, ny
        s = sx
        nx = vp.x + rx * s
        if v_anchor == "top":
            ny = vp.y + ry * s
        elif v_anchor == "bottom":
            ny = vp.y + vp.h - (self.ref_vh - ry) * s
        else:
            ny = vp.y + vp.h * 0.5 + (ry - self.ref_vh * 0.5) * s
        return nx, ny
