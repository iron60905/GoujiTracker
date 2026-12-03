"""极速高精度出牌池识别器：FastPoolRecognizer（1:1 原生灰度模板 + 亮牌面定位）。

设计原理（针对 PC 端 2D 固定渲染扑克牌面）：
  1. 空池秒杀 + 亮牌面定位（< 0.1ms）：
     桌面为暗绿底，牌面为亮白/浅底。按列统计顶部亮像素，找出连续宽度 ≥ 50px
     的牌面段 [seg_x0, seg_x1]；无牌面段直接返回空，有牌时只裁该局部子图搜索。
  2. 单尺度灰度 NCC 匹配（~1.5–3ms/池）：
     使用从出牌池 1:1 裁出的 16 类原生灰度模板（templates/pool/*.png）。
     TM_CCOEFF_NORMED 对线性亮度/对比度严格不变，天然通杀红/黑花色以及历史
     红蓝互换录屏。
  3. 几何防误报 + 跨类 NMS：
     - 一张牌宽 ~90px，整手牌最右端 40px 内是右上角总张数角标区，绝无新牌角；
     - 跨类中心距 NMS（dx < 18 且 dy < 24）彻底杜绝同牌重复计数与相似字形冲突；
     - 大王/小王除 JOK/jok 字形区分外，再用暗笔画色差 max(B,G,R)-min(B,G,R)
       双重确认（彩色=大王，黑白=小王，免疫红蓝互换）。
"""
import os
from collections import Counter

import cv2
import numpy as np

from .paths import TEMPLATE_DIR

STATUS_EMPTY = "empty"
STATUS_OK = "ok"
STATUS_SUSPICIOUS = "suspicious"

POOL_TEMPLATE_DIR = os.path.join(TEMPLATE_DIR, "pool")
POOL_SUIT_DIR = os.path.join(TEMPLATE_DIR, "pool_suits")
SUIT_FILES = {
    "♠": "spade.png",
    "♥": "heart.png",
    "♣": "club.png",
    "♦": "diamond.png",
}

# 匹配阈值（1:1 原生模板真牌普遍 0.85–0.99）
DEFAULT_THR = 0.72
EAGLE_THR = 0.68
JOKER_THR = 0.70
SUIT_THR = 0.65

# 牌面亮列检测参数（参考分辨率 1976x1244 下）
BRIGHT_GRAY_THR = 175
DIM_BRIGHT_GRAY_THR = 95     # 烧牌/解烧等半透明灰蒙板下的牌面亮底阈值
DIM_BG_P35_THR = 62.0        # 背景 p35 低于此值判定为灰蒙板暗态（正常桌面 ~80，蒙板 ~40）
MIN_BRIGHT_COL_PX = 24
MIN_CARD_SPAN_W = 48
MAX_GAP_PX = 10
RIGHT_BADGE_MARGIN = 40  # 最右端总张数角标排除宽度

# 跨类 NMS 中心距离阈值（出牌池相邻牌步距 ~29.5px）
NMS_DX = 18.0
NMS_DY = 24.0


def _is_dim_overlay(gray) -> bool:
    """检测 ROI 是否处于烧牌/解烧等半透明灰色蒙板暗态。"""
    if gray is None or gray.size == 0:
        return False
    return float(np.percentile(gray, 35)) < DIM_BG_P35_THR


def _joker_is_colored(crop_bgr, dark_thr=175, chroma_thr=45.0):
    """判别 JOKER/花色笔画是否为彩色（大王/红花色=高色差，小王/黑花色=低色差）。

    使用通道极差 max(B,G,R)-min(B,G,R) 而非单一色相，同时兼容实盘原色（红大王）
    与历史红蓝互换录屏（蓝大王）；支持灰蒙板暗态自适应阈值。
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return False
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    dark = gray < dark_thr
    if int(dark.sum()) < 12:
        return False
    px = crop_bgr[dark].astype(np.int16)
    chroma = px.max(axis=1) - px.min(axis=1)
    return float(np.percentile(chroma, 80)) >= chroma_thr


def _find_card_spans(gray, bright_thr=BRIGHT_GRAY_THR):
    """在灰度 ROI 中定位所有连续亮牌面水平段 [(x0, x1), ...]。"""
    h, w = gray.shape[:2]
    y0 = min(6, h)
    y1 = min(max(76, int(h * 0.72)), h)
    band = gray[y0:y1, :]
    if band.size == 0:
        return []
    col_bright = (band >= bright_thr).sum(axis=0) >= min(MIN_BRIGHT_COL_PX, band.shape[0] // 2)
    # 合并小缝隙（牌边暗线/鹰章/花色竖列）
    raw = []
    start = None
    for x, ok in enumerate(col_bright):
        if ok and start is None:
            start = x
        elif not ok and start is not None:
            raw.append([start, x])
            start = None
    if start is not None:
        raw.append([start, w])
    if not raw:
        return []
    merged = [raw[0]]
    for s, e in raw[1:]:
        if s - merged[-1][1] <= MAX_GAP_PX:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if (e - s) >= MIN_CARD_SPAN_W]


class FastPoolRecognizer:
    """1:1 原生灰度模板出牌池识别器。"""

    def __init__(self, config=None, template_dir=POOL_TEMPLATE_DIR,
                 suit_dir=POOL_SUIT_DIR):
        self.config = config
        self.template_dir = template_dir
        self.suit_dir = suit_dir
        self.templates = {}       # key -> gray ndarray
        self.suit_templates = {}  # suit symbol ('♠','♥','♣','♦') -> gray ndarray
        self._ref_pool_h = {}     # label -> ref height（用于非标准窗口缩放归一化）
        self._load_templates()
        self._load_suit_templates()
        self._load_ref_sizes()

    def _load_templates(self):
        self.templates.clear()
        if not os.path.isdir(self.template_dir):
            return
        for fn in sorted(os.listdir(self.template_dir)):
            if not fn.lower().endswith(".png"):
                continue
            key = os.path.splitext(fn)[0]
            # 允许同牌型多变体命名如 A_1.png -> key='A'
            if "_" in key:
                base, suffix = key.rsplit("_", 1)
                if suffix.isdigit():
                    key = base
            path = os.path.join(self.template_dir, fn)
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is not None and img.size > 0:
                self.templates.setdefault(key, []).append(img)

    def _load_suit_templates(self):
        self.suit_templates.clear()
        if not os.path.isdir(self.suit_dir):
            return
        for sym, fn in SUIT_FILES.items():
            path = os.path.join(self.suit_dir, fn)
            if not os.path.isfile(path):
                continue
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is not None and img.size > 0:
                self.suit_templates[sym] = img

    def _load_ref_sizes(self):
        if self.config is None:
            return
        pools = (self.config.data.get("roi") or {}).get("played_pools") or {}
        for lbl, r in pools.items():
            if r and r.get("h"):
                self._ref_pool_h[lbl] = int(r["h"])

    @property
    def available(self):
        return len(self.templates) >= 13

    def describe(self):
        return f"极速灰度模板（{len(self.templates)} 类原生牌角）"

    def _normalize_scale(self, roi_bgr, label=None):
        """若实盘窗口尺寸与参考尺寸存在缩放差异，将 ROI 等比缩放到参考尺度。

        上采样使用 INTER_CUBIC 保留低分窗口下的牌角锐度，下采样使用 INTER_AREA 防混叠。
        """
        if label and label in self._ref_pool_h:
            ref_h = self._ref_pool_h[label]
            h, w = roi_bgr.shape[:2]
            if ref_h > 0 and h > 0 and abs(h - ref_h) / float(ref_h) > 0.025:
                scale = ref_h / float(h)
                nw = max(1, int(round(w * scale)))
                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
                return cv2.resize(roi_bgr, (nw, ref_h), interpolation=interp)
        return roi_bgr

    def detect_boxes(self, roi_bgr, label=None):
        """返回 [(x, y, w, h, key, score), ...]（按 x 升序）。"""
        if roi_bgr is None or roi_bgr.size == 0 or not self.templates:
            return []
        roi = self._normalize_scale(roi_bgr, label=label)
        h, w = roi.shape[:2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        dim = _is_dim_overlay(gray)
        bright_thr = DIM_BRIGHT_GRAY_THR if dim else BRIGHT_GRAY_THR
        eagle_bg_thr = 85.0 if dim else 155.0
        card_bg_thr = float(DIM_BRIGHT_GRAY_THR) if dim else float(BRIGHT_GRAY_THR)
        chroma_thr = 22.0 if dim else 45.0

        spans = _find_card_spans(gray, bright_thr=bright_thr)
        if not spans:
            return []

        # 合并亮牌面搜索区间（通常只有一个段；极少数情况多段也统一覆盖）
        # 取最宽段作为主牌区，避免左侧头像残留白边混入
        spans.sort(key=lambda s: s[1] - s[0], reverse=True)
        seg_x0, seg_x1 = spans[0]
        sx0 = max(0, seg_x0 - 4)
        sx1 = min(w, seg_x1 + 4)

        # 自动定位白牌面上沿 seg_y0：即使 ROI 上方多留了 20~50px 绿桌余量（如多客户端/
        # 安卓模拟器适配），也始终精准贴合牌面上沿搜索左上角点数，不再受固定 [:60] 截断。
        seg_w = max(1, seg_x1 - seg_x0)
        row_bright = (gray[:, seg_x0:seg_x1] >= bright_thr).sum(axis=1) >= min(24, max(8, seg_w // 4))
        bright_rows = np.where(row_bright)[0]
        seg_y0 = int(bright_rows[0]) if len(bright_rows) else 0
        ry0 = max(0, seg_y0 - 4)

        top_reg = gray[ry0:min(h, ry0 + 60), sx0:sx1]
        top_jok = gray[ry0:min(h, ry0 + 78), sx0:sx1]

        candidates = []  # (score, key, x, y, tw, th)
        for key, tpls in self.templates.items():
            is_joker = key in ("大王", "小王")
            is_eagle = key == "鹰"
            search = top_jok if is_joker else top_reg
            sh, sw = search.shape[:2]
            thr = EAGLE_THR if is_eagle else (JOKER_THR if is_joker else DEFAULT_THR)

            for tpl in tpls:
                th, tw = tpl.shape[:2]
                if th > sh or tw > sw:
                    continue
                res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(res >= thr)
                if not len(xs):
                    continue
                # 局部峰值粗筛，减少排序开销
                for y, x in zip(ys, xs):
                    score = float(res[y, x])
                    gx = int(x) + sx0
                    gy = int(y) + ry0
                    cx = gx + tw * 0.5
                    # 排除整手牌最右端总张数角标区（最后一张牌宽 ~85px，角标在最右 40px 内）
                    if cx > seg_x1 - RIGHT_BADGE_MARGIN:
                        continue
                    candidates.append((score, key, gx, gy, tw, th))

        if not candidates:
            return []

        candidates.sort(key=lambda c: c[0], reverse=True)
        kept = []
        for score, key, gx, gy, tw, th in candidates:
            cx = gx + tw * 0.5
            cy = gy + th * 0.5
            # 跨类 NMS
            conflict = False
            for _, _, kx, ky, kw, kh in kept:
                if abs(cx - (kx + kw * 0.5)) < NMS_DX and abs(cy - (ky + kh * 0.5)) < NMS_DY:
                    conflict = True
                    break
            if conflict:
                continue
            # 亮底校验：确保命中在真实牌面上，而非暗色桌面/气泡
            patch_g = gray[gy:gy + th, gx:gx + tw]
            if patch_g.size == 0:
                continue
            if key == "鹰":
                if float(np.percentile(patch_g, 92)) < eagle_bg_thr:
                    continue
            else:
                if float(np.percentile(patch_g, 85)) < card_bg_thr:
                    continue
            # 大王/小王用暗笔画色差二次确认
            if key in ("大王", "小王"):
                patch_bgr = roi[gy:gy + th, gx:gx + tw]
                key = "大王" if _joker_is_colored(
                    patch_bgr, dark_thr=bright_thr, chroma_thr=chroma_thr) else "小王"
            kept.append((score, key, gx, gy, tw, th))

        kept.sort(key=lambda c: c[2])
        return [(gx, gy, tw, th, key, score) for score, key, gx, gy, tw, th in kept]

    def _detect_suit(self, roi_bgr, gray, gx, gy, tw, th, key, dim=False):
        """识别单张普通牌点数正下方的花色（♠/♥/♣/♦）；大王/小王/鹰返回 ''，不确定返回 '?'。"""
        if key in ("大王", "小王", "鹰") or not self.suit_templates:
            return ""
        h, w = gray.shape[:2]
        sy0 = max(0, gy + th - 2)
        sy1 = min(h, gy + th + 30)
        sx0 = max(0, gx - 4)
        sx1 = min(w, gx + tw + 4)
        sub_g = gray[sy0:sy1, sx0:sx1]
        sub_bgr = roi_bgr[sy0:sy1, sx0:sx1]
        if sub_g.size == 0 or sub_g.shape[0] < 16 or sub_g.shape[1] < 16:
            return "?"
        # 先按暗笔画色差分组（红组 ♥/♦ vs 黑组 ♠/♣），避免跨色误判
        dark_thr = DIM_BRIGHT_GRAY_THR if dim else BRIGHT_GRAY_THR
        chroma_thr = 22.0 if dim else 45.0
        is_colored = _joker_is_colored(sub_bgr, dark_thr=dark_thr, chroma_thr=chroma_thr)
        candidates = ("♥", "♦") if is_colored else ("♠", "♣")
        best_sym, best_score = "?", -1.0
        for sym in candidates:
            tpl = self.suit_templates.get(sym)
            if tpl is None:
                continue
            th_s, tw_s = tpl.shape[:2]
            if th_s > sub_g.shape[0] or tw_s > sub_g.shape[1]:
                continue
            sc = float(cv2.matchTemplate(sub_g, tpl, cv2.TM_CCOEFF_NORMED).max())
            if sc > best_score:
                best_score = sc
                best_sym = sym
        return best_sym if best_score >= SUIT_THR else "?"

    def recognize_with_suits(self, roi_bgr, label=None):
        """识别出牌池并返回 (Counter, status, suit_signature)。

        suit_signature 为按 x 升序的 ((suit, key), ...) 元组，例如
        (('♣', 'K'), ('♣', 'K'), ('♣', 'K'))，用于精确区分不同花色的同点数手牌。
        """
        if roi_bgr is None or roi_bgr.size == 0:
            return Counter(), STATUS_EMPTY, ()
        roi = self._normalize_scale(roi_bgr, label=label)
        boxes = self.detect_boxes(roi, label=None)
        if not boxes:
            return Counter(), STATUS_EMPTY, ()
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        dim = _is_dim_overlay(gray)
        cnt = Counter()
        sig = []
        for gx, gy, tw, th, key, _score in boxes:
            cnt[key] += 1
            suit = self._detect_suit(roi, gray, gx, gy, tw, th, key, dim=dim)
            sig.append((suit, key))
        return cnt, STATUS_OK, tuple(sig)

    def recognize_status(self, roi_bgr, label=None):
        """识别出牌池，返回 (Counter, status)，兼容 PoolYoloRecognizer 接口。"""
        if roi_bgr is None or roi_bgr.size == 0:
            return Counter(), STATUS_EMPTY
        boxes = self.detect_boxes(roi_bgr, label=label)
        if not boxes:
            return Counter(), STATUS_EMPTY
        cnt = Counter(b[4] for b in boxes)
        return cnt, STATUS_OK

    def recognize(self, roi_bgr, label=None):
        return self.recognize_status(roi_bgr, label=label)[0]

    def recognize_accurate(self, roi_bgr, label=None):
        return self.recognize_status(roi_bgr, label=label)
