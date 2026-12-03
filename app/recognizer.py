"""牌角识别器（模板匹配）。

从 templates/ 加载主播用 template_builder.py 标注好的牌角模板，
把新裁剪的牌角图转灰度、归一化尺寸后与全部模板做归一化相关匹配，
返回最接近的牌型主键与置信度。
"""
import json
import os

import cv2
import numpy as np

from .paths import TEMPLATE_DIR

# 特殊牌：角标靠整块彩色图案区分，走多尺度彩色模板匹配（普通数字走灰度字形）
SPECIAL_KEYS = ("鹰", "大王", "小王")


def _warm_regions(bgr, min_area=40, close_kernel=13):
    """暖色（红/橙）连通域 bbox 列表 [ (x, y, w, h), ... ]。

    闭运算合并鹰章被白字拆散的碎片；红心/方块牌面也会产生暖色区域，
    但 eagle 匹配在各自小块上跑、找不到鹰章即 0 命中，不误报。
    """
    if bgr is None or bgr.size == 0:
        return []
    b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    warm = ((r - b) > 8) & (r > 100) & (g > 60)
    mask = warm.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            np.ones((close_kernel, close_kernel), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    return [tuple(stats[i][:4]) for i in range(1, n)
            if stats[i][cv2.CC_STAT_AREA] >= min_area]


def glyph_blobs(bgr):
    """找暗色字形块（牌角数字/汉字）。返回 [ (x,y,w,h,area), ... ]。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, dark = cv2.threshold(gray, 130, 255, cv2.THRESH_BINARY_INV)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    return [tuple(stats[i]) for i in range(1, n)
            if 10 <= stats[i][2] <= 68 and 10 <= stats[i][3] <= 84 and 30 <= stats[i][4] <= 2600]


def tight_crop(bgr, blob, pad=None):
    """围绕一个字形块紧致裁剪，留少量白边。"""
    x, y, w, h, _ = blob
    pad = pad if pad is not None else max(4, min(w, h) // 4)
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(bgr.shape[1], x + w + pad)
    y1 = min(bgr.shape[0], y + h + pad)
    return bgr[y0:y1, x0:x1]


def retighten_gray(gray):
    """把模板按字形并集紧致重裁，使字形占比与识别端 tight_crop 一致。

    手动画框的模板常带多余留白，字形占画布比例与实时裁剪不一致，
    会把匹配分压到 0.5~0.6。按全部字形块的并集重裁可消除这种比例偏差。
    """
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    blobs = glyph_blobs(bgr)
    if not blobs:
        return gray
    x0 = min(b[0] for b in blobs)
    y0 = min(b[1] for b in blobs)
    x1 = max(b[0] + b[2] for b in blobs)
    y1 = max(b[1] + b[3] for b in blobs)
    w, h = x1 - x0, y1 - y0
    pad = max(4, min(w, h) // 4)
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(gray.shape[1], x1 + pad)
    y1 = min(gray.shape[0], y1 + pad)
    return gray[y0:y1, x0:x1]


class CardRecognizer:
    """加载模板并按模板识别牌角图。"""

    SIZE = 48

    def __init__(self, template_dir=TEMPLATE_DIR):
        self.templates = {}  # key -> [gray48, ...]
        self.color_templates = {}  # key -> [bgr, ...]，用于鹰这种彩色圆章
        self.load(template_dir)

    def load(self, template_dir):
        idx_path = os.path.join(template_dir, "index.json")
        if not os.path.exists(idx_path):
            raise FileNotFoundError(
                "未找到模板（templates/index.json）。请先运行 python scripts/template_builder.py 标注并保存。")
        with open(idx_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        self.templates.clear()
        self.color_templates.clear()
        for key, fnames in index.items():
            for fn in fnames:
                path = os.path.join(template_dir, fn)
                img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    self.templates.setdefault(key, []).append(self._norm(img))
                if key in SPECIAL_KEYS:
                    color = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if color is not None:
                        self.color_templates.setdefault(key, []).append(color)

    GLYPH_H = 34  # 字形归一化目标高度（48×48 画布中字形定高、居中）

    def _norm(self, gray):
        """按字形归一化：把字形缩到固定高度居中放入 48×48。

        旧法是把整张画布 resize 到 48×48。手裁模板留白比识别端 tight_crop
        少（字形占画布 ~90% vs ~75%），归一化后模板字形被放得更大 → CCOEFF
        从 0.98 塌到 0.3。改成按字形 bbox 定高后，裁剪留白多少不再影响匹配。
        """
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        # 排除贴边暗块：池子 ROI 左缘有固定暗竖条，tight_crop 会把裁进最左牌角
        # 的 crop，该竖条连到裁剪边缘 → 撑大字形并集 bbox → 匹配分塌到 0.5。
        # tight_crop 对真字形至少留 4px 边距，贴边块必为污染，直接忽略。
        blobs = [b for b in glyph_blobs(bgr)
                 if b[0] > 0 and b[1] > 0
                 and b[0] + b[2] < gray.shape[1] and b[1] + b[3] < gray.shape[0]]
        if blobs:
            x0 = min(b[0] for b in blobs)
            y0 = min(b[1] for b in blobs)
            x1 = max(b[0] + b[2] for b in blobs)
            y1 = max(b[1] + b[3] for b in blobs)
            g = gray[y0:y1, x0:x1]
        else:
            g = gray
        gh, gw = g.shape
        if gh == 0 or gw == 0:
            return cv2.resize(gray, (self.SIZE, self.SIZE))
        s = self.GLYPH_H / max(gh, gw)  # 按较长边缩放，保证等比后不超画布
        r = cv2.resize(g, (max(1, int(gw * s)), max(1, int(gh * s))),
                       interpolation=cv2.INTER_AREA)
        c = np.full((self.SIZE, self.SIZE), 255, np.uint8)
        y0 = (self.SIZE - r.shape[0]) // 2
        x0 = (self.SIZE - r.shape[1]) // 2
        c[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
        return c

    def recognize(self, crop_bgr, threshold=0.5, keys=None):
        """识别一张牌角图，返回 (牌型主键, 置信度)；低于阈值返回 (None, score)。

        keys 限定候选牌型（缺省全部）。普通字形块排除 大王/小王/鹰 5 个模板，
        省掉每次 ~25% 的 matchTemplate（王/鹰走专用通道，灰度匹配只会误报）。
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return None, 0.0
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        q = self._norm(gray)
        best_key, best_score = None, -2.0
        for key in (keys if keys is not None else self.templates.keys()):
            for t in self.templates.get(key, []):
                score = cv2.matchTemplate(t, q, cv2.TM_CCOEFF_NORMED)[0][0]
                if score > best_score:
                    best_key, best_score = key, score
        if best_score < threshold:
            return None, best_score
        return best_key, best_score

    def detect_special(self, roi_bgr, threshold=0.6, scales=None, keys=None):
        """在 ROI 内按彩色模板多尺度匹配检测 鹰/大王/小王 牌角。

        特殊牌角是整块彩色图案（大王/小王为细窄碎裂竖条、鹰为圆章），不属于
        glyph_blobs() 的暗色字形管线。这里保留模板原色做多尺度匹配，
        返回 [(key, score, x, y, w, h), ...]，跨牌型按中心点非极大值抑制去重。
        """
        if roi_bgr is None or roi_bgr.size == 0:
            return []
        if keys is None:
            keys = SPECIAL_KEYS
        if scales is None:
            scales = np.linspace(0.45, 1.15, 15)

        h_img, w_img = roi_bgr.shape[:2]
        candidates = []
        for key in keys:
            for tpl in self.color_templates.get(key, []):
                h0, w0 = tpl.shape[:2]
                for scale in scales:
                    w = max(8, int(round(w0 * float(scale))))
                    h = max(8, int(round(h0 * float(scale))))
                    if w >= w_img or h >= h_img:
                        continue
                    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
                    scaled = cv2.resize(tpl, (w, h), interpolation=interpolation)
                    res = cv2.matchTemplate(roi_bgr, scaled, cv2.TM_CCOEFF_NORMED)
                    ys, xs = np.where(res >= threshold)
                    for y, x in zip(ys, xs):
                        candidates.append((key, float(res[y, x]), int(x), int(y), w, h))

        candidates.sort(key=lambda item: item[1], reverse=True)
        kept = []
        for cand in candidates:
            key, score, x, y, w, h = cand
            cx, cy = x + w / 2, y + h / 2
            duplicate = False
            for _k, _s, kx, ky, kw, kh in kept:
                kcx, kcy = kx + kw / 2, ky + kh / 2
                if (abs(cx - kcx) < max(w, kw) * 0.65
                        and abs(cy - kcy) < max(h, kh) * 0.65):
                    duplicate = True
                    break
            if not duplicate:
                kept.append(cand)
        return kept

    def detect_eagles(self, roi_bgr, threshold=0.72, scales=None):
        """在 ROI 内检测鹰牌（彩色模板多尺度，粗到细），返回 [(key, score, x, y, w, h), ...]。

        先定位暖色（红/橙）连通域，只在每个暖色区域的小块上做 8 尺度模板匹配：
        多数池子没有鹰 → 直接跳过；红心/方块牌面的暖色区域虽会命中门槛，
        但小块上找不到鹰章即 0 命中，不误报。相比整池 8 尺度匹配省 ~500ms，
        且裁剪后干扰更少、分数更稳。

        巨块兜底：相邻红面牌（红心/方块）会把鹰章闭运算合并进 >120px 巨块，
        尺寸过滤会把巨块直接跳过 → 挂鹰玩法的鹰漏检（如 684/692/808）。当存在
        巨块暖色且小块路径 0 命中时，整池小尺度再匹配一轮兜底（只在这种情况才
        跑整池，无暖色池子开销不变）。
        """
        if scales is None:
            scales = np.linspace(0.45, 0.8, 8)
        hits = []
        has_big = False
        for (x, y, w, h) in _warm_regions(roi_bgr):
            # 鹰章 ~40-60px 方形；整块牌背/大红心被闭运算合并成 >120px 巨块，
            # 太小(<20px)的杂点是噪点，都不可能是鹰章 → 跳过单块匹配
            if w < 20 or h < 20:
                continue
            if w > 120 or h > 120:
                has_big = True
                continue
            pad = 12
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(roi_bgr.shape[1], x + w + pad), min(roi_bgr.shape[0], y + h + pad)
            crop = roi_bgr[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            for key, score, cx, cy, cw, ch in self.detect_special(
                    crop, threshold=threshold, scales=scales, keys=("鹰",)):
                hits.append((key, score, x0 + cx, y0 + cy, cw, ch))
        if has_big and not hits:
            for key, score, cx, cy, cw, ch in self.detect_special(
                    roi_bgr, threshold=threshold, scales=scales, keys=("鹰",)):
                hits.append((key, score, cx, cy, cw, ch))
        return hits

    def recognize_roi(self, roi_bgr, threshold=0.5):
        """识别 ROI 内所有牌角，返回牌型主键列表（含重复）。"""
        out = []
        for blob in glyph_blobs(roi_bgr):
            crop = tight_crop(roi_bgr, blob)
            key, score = self.recognize(crop, threshold)
            if key:
                out.append(key)
        return out
