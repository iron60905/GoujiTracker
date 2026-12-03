"""买3/买4/进贡飞牌追踪器（分辨率无关，纯 OpenCV + NumPy）。

原理：
  在买3/买4/进贡阶段，每张流转牌都从来源座位沿匀速直线飞向目标座位，
  落地后停靠在目标座位头像旁。
  1. 自动将高分辨率画面缩放到 ~960px 宽做检测（提速 4~5 倍，单轮耗时 <0.15s）。
  2. 以动画前的空桌帧为背景，做前景差分 + 亮牌面提取，得到每帧中“未重叠的单张飞牌”中心 (t, x, y)。
  3. 用恒速线性追踪把相邻帧的单张牌连成短轨迹段，再合并共线同速轨迹段，跨越中央交叉遮挡。
  4. 将每条有效飞行轨迹与 6×5=30 条已知有向线段 launch[src] -> land[dst] 做匹配：
     要求方向角吻合 + 垂直距离小 + 轨迹点落在起终点线段范围内（彻底杜绝同侧三座位共线误判）。
  5. 汇总每个座位的 in_count / out_count，输出净手牌变化 delta = in_count - out_count，
     并做全局守恒校验（sum(in) == sum(out)）。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .paths import TEMPLATE_DIR
from .pool_fast import _joker_is_colored
from .viewport import Viewport, ViewportMapper, detect_content_viewport


@dataclass
class TransferEvent:
    """单张飞牌的追踪结果。"""
    src: str
    dst: str
    points: List[Tuple[float, float, float]]  # [(t, x, y), ...]（原始帧坐标系）
    vx: float                                  # px / sec（原始帧坐标系）
    vy: float                                  # px / sec（原始帧坐标系）
    seg_err: float                             # 轨迹点到 src->dst 线段的平均垂直误差(px)
    angle_deg: float                           # 飞行方向与 src->dst 方向的夹角(度)
    card: str = ""                             # 识别出的牌面点数（如 "3"/"4"/"2"/"大王"/"小王"/"鹰"）
    card_score: float = 0.0                    # 牌面识别平均置信度


@dataclass
class TransferResult:
    """整轮买3/买4/进贡的结算结果。"""
    events: List[TransferEvent] = field(default_factory=list)
    in_counts: Dict[str, int] = field(default_factory=dict)
    out_counts: Dict[str, int] = field(default_factory=dict)
    deltas: Dict[str, int] = field(default_factory=dict)
    conserved: bool = True


# 电脑小程序版（1992x1256，含顶部 89px 微信标题栏）参考布局，运行时按内容视口自动等比+锚点映射
DEFAULT_PC_LAYOUT = {
    "ref_size": {"w": 1992, "h": 1256},
    "ref_viewport": {"x": 0, "y": 89, "w": 1992, "h": 1167},
    "card_size": {"w": 95, "h": 128},
    "hand_top_y": 890,  # 底部己方手牌区上沿
    # launch：牌从该座位飞出时的起始中心；land：牌停靠在该座位旁时的落地中心
    "seats": {
        "己":     {"launch": [996, 940],  "land": [250, 1180]},
        "上家":   {"launch": [145, 680],  "land": [295, 745]},
        "上联邦": {"launch": [145, 345],  "land": [295, 405]},
        "对门":   {"launch": [996, 165],  "land": [1155, 225]},
        "下联邦": {"launch": [1848, 345], "land": [1695, 405]},
        "下家":   {"launch": [1848, 680], "land": [1695, 745]},
    },
}

# 手机录屏（1280x592）参考布局，用于离线对比测试
DEFAULT_MOBILE_LAYOUT = {
    "ref_size": {"w": 1280, "h": 592},
    "card_size": {"w": 49, "h": 66},
    "hand_top_y": 430,
    "seats": {
        "己":     {"launch": [640, 460], "land": [190, 540]},
        "上家":   {"launch": [140, 310], "land": [220, 330]},
        "上联邦": {"launch": [140, 130], "land": [225, 160]},
        "对门":   {"launch": [640,  45], "land": [730,  75]},
        "下联邦": {"launch": [1140, 130], "land": [1055, 160]},
        "下家":   {"launch": [1140, 310], "land": [1055, 330]},
    },
}


def _scale_layout(layout: dict, frame_w: int, frame_h: int,
                  vp: Optional[Viewport] = None) -> dict:
    ref = layout["ref_size"]
    ref_w, ref_h = int(ref["w"]), int(ref["h"])
    rv = layout.get("ref_viewport")
    ref_vp = None
    if isinstance(rv, dict) and int(rv.get("w", 0)) > 0 and int(rv.get("h", 0)) > 0:
        ref_vp = (int(rv.get("x", 0)), int(rv.get("y", 0)), int(rv["w"]), int(rv["h"]))
    elif ref_w == 1992 and ref_h == 1256:
        # 兼容旧 config.json 中未写 ref_viewport 的 PC 布局
        ref_vp = (0, 89, 1992, 1167)

    if vp is None:
        vp = Viewport(0, 0, frame_w, frame_h, frame_w, frame_h)

    mapper = ViewportMapper(ref_w, ref_h, ref_viewport=ref_vp)
    c_scale = mapper.card_scale(vp)
    sx = vp.w / float(mapper.ref_vw) if mapper.valid else frame_w / float(ref_w)
    sy = vp.h / float(mapper.ref_vh) if mapper.valid else frame_h / float(ref_h)

    seats = {}
    for label, info in layout["seats"].items():
        lx, ly = info["launch"]
        dx, dy = info["land"]
        seats[label] = {
            "launch": mapper.map_point(lx, ly, vp, key=label),
            "land": mapper.map_point(dx, dy, vp, key=label),
        }
    _, hand_y = mapper.map_point(ref_w * 0.5, layout["hand_top_y"], vp, key="hand_region_self")
    return {
        "w": frame_w,
        "h": frame_h,
        "sx": sx,
        "sy": sy,
        "card_w": layout["card_size"]["w"] * c_scale,
        "card_h": layout["card_size"]["h"] * c_scale,
        "hand_top_y": int(round(hand_y)),
        "seats": seats,
    }


def detect_single_cards(
    frame: np.ndarray,
    bg_frame: np.ndarray,
    scaled: dict,
) -> List[Tuple[float, float, int, int]]:
    """提取当前帧中“未严重重叠的单张飞牌”列表: [(cx, cy, w, h), ...]。"""
    H, W = frame.shape[:2]
    y_lim = min(H, scaled["hand_top_y"])
    roi_f = frame[:y_lim]
    roi_bg = bg_frame[:y_lim]

    diff = cv2.absdiff(roi_f, roi_bg).max(axis=2)
    b, g, r = roi_f[:, :, 0], roi_f[:, :, 1], roi_f[:, :, 2]
    is_white = (b > 170) & (g > 170) & (r > 170)
    is_red_suit = (r > 150) & (cv2.subtract(r, g) > 50)
    mask = ((is_white | is_red_suit) & (diff > 35)).astype(np.uint8) * 255

    k_close = max(5, int(round(scaled["card_w"] * 0.22)) | 1)
    k_open = max(3, int(round(scaled["card_w"] * 0.08)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k_open, k_open), np.uint8))

    cw, ch = scaled["card_w"], scaled["card_h"]
    num, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    cards: List[Tuple[float, float, int, int]] = []
    for i in range(1, num):
        _x, _y, w, h, area = stats[i]
        if (0.72 * cw <= w <= 1.32 * cw
                and 0.72 * ch <= h <= 1.32 * ch
                and area >= 0.45 * cw * ch):
            cards.append((float(centroids[i][0]), float(centroids[i][1]), int(w), int(h)))
    return cards


class _Tracklet:
    """恒速直线短轨迹。"""

    def __init__(self, t: float, x: float, y: float):
        self.points: List[Tuple[float, float, float]] = [(t, x, y)]
        self.vx: float = 0.0
        self.vy: float = 0.0
        self.has_vel: bool = False
        self.last_t: float = t

    def predict(self, t: float) -> Tuple[float, float]:
        dt = t - self.points[-1][0]
        if not self.has_vel:
            return self.points[-1][1], self.points[-1][2]
        return self.points[-1][1] + self.vx * dt, self.points[-1][2] + self.vy * dt

    def add(self, t: float, x: float, y: float) -> None:
        self.points.append((t, x, y))
        self.last_t = t
        self._refit()

    def _refit(self) -> None:
        if len(self.points) < 2:
            return
        ts = np.array([p[0] for p in self.points], dtype=np.float64)
        xs = np.array([p[1] for p in self.points], dtype=np.float64)
        ys = np.array([p[2] for p in self.points], dtype=np.float64)
        t_mean = ts.mean()
        denom = float(np.sum((ts - t_mean) ** 2))
        if denom > 1e-9:
            self.vx = float(np.sum((ts - t_mean) * (xs - xs.mean())) / denom)
            self.vy = float(np.sum((ts - t_mean) * (ys - ys.mean())) / denom)
            self.has_vel = True

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def eval_at(self, t: float) -> Tuple[float, float]:
        ts = np.array([p[0] for p in self.points], dtype=np.float64)
        xs = np.array([p[1] for p in self.points], dtype=np.float64)
        ys = np.array([p[2] for p in self.points], dtype=np.float64)
        t0 = float(ts.mean())
        return float(xs.mean() + self.vx * (t - t0)), float(ys.mean() + self.vy * (t - t0))

    def residual_rmse(self) -> float:
        if len(self.points) < 3:
            return 0.0
        errs = []
        for t, x, y in self.points:
            px, py = self.eval_at(t)
            errs.append((x - px) ** 2 + (y - py) ** 2)
        return math.sqrt(sum(errs) / len(errs))


def _match_segment(
    tr: _Tracklet,
    seats: Dict[str, dict],
    cw: float,
) -> Optional[Tuple[str, str, float, float]]:
    """在 6×5=30 条有向线段 launch[src] -> land[dst] 中找最匹配的一条。

    约束：
      1. 飞行方向与线段方向夹角 <= 20°
      2. 所有观测点沿线段的归一化投影 s 落在 [-0.22, 1.18] 之间（防同侧三座共线误判）
      3. 观测点到线段的平均垂直距离 <= 1.8 * card_w
    """
    speed = tr.speed
    if speed < 1e-6:
        return None
    vux, vuy = tr.vx / speed, tr.vy / speed

    best = None
    best_cost = float("inf")
    labels = list(seats.keys())

    for src in labels:
        sx, sy = seats[src]["launch"]
        for dst in labels:
            if dst == src:
                continue
            dx, dy = seats[dst]["land"]
            seg_dx, seg_dy = dx - sx, dy - sy
            seg_len = math.hypot(seg_dx, seg_dy)
            if seg_len < cw:
                continue
            sux, suy = seg_dx / seg_len, seg_dy / seg_len

            cos_a = max(-1.0, min(1.0, vux * sux + vuy * suy))
            ang_deg = math.degrees(math.acos(cos_a))
            # 实测所有真飞牌夹角均在 0°~5°；对仅 2 点的短轨迹更严格（<=5°），防误连
            max_ang = 5.0 if len(tr.points) <= 2 else 8.0
            if ang_deg > max_ang:
                continue

            perps = []
            projs = []
            for _t, x, y in tr.points:
                rx, ry = x - sx, y - sy
                proj = (rx * sux + ry * suy) / seg_len
                perp = abs(rx * suy - ry * sux)
                projs.append(proj)
                perps.append(perp)

            if min(projs) < -0.22 or max(projs) > 1.18:
                continue
            mean_perp = sum(perps) / len(perps)
            # 真飞牌实测误差均 <= 0.20*cw（~19px）；收紧到 0.38*cw（~36px），挡掉交叉幻影
            max_perp = cw * (0.30 if len(tr.points) <= 2 else 0.38)
            if mean_perp > max_perp:
                continue

            # 综合代价：垂直误差（归一化到牌宽）+ 角度误差
            cost = (mean_perp / cw) + (ang_deg / 12.0)
            if cost < best_cost:
                best_cost = cost
                best = (src, dst, mean_perp, ang_deg)
    return best


_POOL_TEMPLATES_CACHE: Optional[Dict[str, List[np.ndarray]]] = None


def _get_pool_templates() -> Dict[str, List[np.ndarray]]:
    """懒加载 templates/pool/*.png 的多尺度灰度模板（每类 3 档尺度，进程内只加载一次）。"""
    global _POOL_TEMPLATES_CACHE
    if _POOL_TEMPLATES_CACHE is not None:
        return _POOL_TEMPLATES_CACHE
    tdir = os.path.join(TEMPLATE_DIR, "pool")
    out: Dict[str, List[np.ndarray]] = {}
    if os.path.isdir(tdir):
        for fn in os.listdir(tdir):
            if not fn.endswith(".png"):
                continue
            key = os.path.splitext(fn)[0]
            img = cv2.imdecode(np.fromfile(os.path.join(tdir, fn), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None or img.size == 0:
                continue
            scaled_list = []
            for sc in (0.90, 1.0, 1.10):
                tw = int(round(img.shape[1] * sc))
                th = int(round(img.shape[0] * sc))
                if tw >= 4 and th >= 4:
                    scaled_list.append(cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA))
            if scaled_list:
                out[key] = scaled_list
    _POOL_TEMPLATES_CACHE = out
    return out


def recognize_flying_card(
    work_frames: List[Tuple[float, np.ndarray]],
    points: List[Tuple[float, float, float]],
    cw: float,
    ch: float,
    max_samples: int = 5,
    min_score: float = 0.65,
) -> Tuple[str, float]:
    """从一条飞行轨迹的若干清晰帧中裁剪牌角，用出牌池模板投票识别具体牌面。"""
    tpls = _get_pool_templates()
    if not tpls or not points:
        return "", 0.0

    # 按时间戳索引帧，取均匀分布的最多 max_samples 个轨迹点投票
    frame_by_t = {t: fr for t, fr in work_frames}
    if len(points) <= max_samples:
        sample_pts = points
    else:
        idxs = np.linspace(0, len(points) - 1, max_samples, dtype=int)
        sample_pts = [points[i] for i in idxs]

    votes: Counter = Counter()
    score_sum: Dict[str, float] = {}

    for t, cx, cy in sample_pts:
        fr = frame_by_t.get(t)
        if fr is None or not fr.size:
            continue
        fh, fw = fr.shape[:2]
        x0 = max(0, int(round(cx - cw * 0.55)))
        y0 = max(0, int(round(cy - ch * 0.55)))
        x1 = min(fw, int(round(cx + cw * 0.55)))
        y1 = min(fh, int(round(cy + ch * 0.55)))
        crop = fr[y0:y1, x0:x1]
        if crop.shape[0] < 10 or crop.shape[1] < 10:
            continue
        # 缩放到标准单牌尺寸 (95x128)，取左上角牌角区与 templates/pool 1:1 匹配
        corner = cv2.resize(crop, (95, 128), interpolation=cv2.INTER_CUBIC)[:78, :48]
        gray = cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY)
        best_k, best_s = None, -1.0
        for key, tlist in tpls.items():
            for tpl in tlist:
                if tpl.shape[0] >= gray.shape[0] or tpl.shape[1] >= gray.shape[1]:
                    continue
                s = float(cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED).max())
                if s > best_s:
                    best_s = s
                    best_k = key
        if best_k is not None and best_s >= min_score:
            # 大小王在灰度下字形相近，用彩色笔画色差二次确认
            if best_k in ("大王", "小王"):
                best_k = "大王" if _joker_is_colored(corner) else "小王"
            votes[best_k] += 1
            score_sum[best_k] = score_sum.get(best_k, 0.0) + best_s

    if not votes:
        return "", 0.0
    winner, cnt = votes.most_common(1)[0]
    return winner, score_sum[winner] / cnt


def analyze_transfer_frames(
    bg_frame: np.ndarray,
    frames: List[Tuple[float, np.ndarray]],
    layout: dict = DEFAULT_PC_LAYOUT,
    work_width: int = 960,
) -> TransferResult:
    """离线分析一段买3/买4/进贡动画帧序列，返回每张飞牌的 (src, dst) 与手牌数变化。"""
    orig_h, orig_w = bg_frame.shape[:2]
    orig_vp = detect_content_viewport(bg_frame)
    if work_width and orig_w > work_width:
        scale = work_width / float(orig_w)
        work_h = int(round(orig_h * scale))
        bg_work = cv2.resize(bg_frame, (work_width, work_h), interpolation=cv2.INTER_AREA)
        work_frames = [
            (t, cv2.resize(f, (work_width, work_h), interpolation=cv2.INTER_AREA))
            for t, f in frames
        ]
    else:
        scale = 1.0
        bg_work = bg_frame
        work_frames = frames

    wh, ww = bg_work.shape[:2]
    work_vp = Viewport(
        x=int(round(orig_vp.x * scale)),
        y=int(round(orig_vp.y * scale)),
        w=max(1, int(round(orig_vp.w * scale))),
        h=max(1, int(round(orig_vp.h * scale))),
        win_w=ww,
        win_h=wh,
    )
    scaled = _scale_layout(layout, ww, wh, vp=work_vp)
    cw = scaled["card_w"]

    # 1. 逐帧检测单张飞牌，并通过恒速预测连成短轨迹
    tracks: List[_Tracklet] = []
    max_step_init = cw * 3.5        # 10fps 跨桌飞牌单帧位移可达 ~2.5 牌宽
    max_pred_err = cw * 0.70        # 已有速度时的预测容差
    max_gap_s = 0.40                # 允许中间短暂遮挡/高分抓屏降帧(6~10fps)的时间间隔（秒）

    for t, frame in work_frames:
        dets = detect_single_cards(frame, bg_work, scaled)
        used_det = set()

        active_indices = [
            i for i, tr in enumerate(tracks)
            if (t - tr.last_t) <= max_gap_s and t > tr.last_t
        ]
        active_indices.sort(key=lambda i: (not tracks[i].has_vel, -len(tracks[i].points)))

        for ti in active_indices:
            tr = tracks[ti]
            px, py = tr.predict(t)
            thresh = max_pred_err if tr.has_vel else max_step_init
            best_j = -1
            best_d = thresh
            for j, (cx, cy, _w, _h) in enumerate(dets):
                if j in used_det:
                    continue
                d = math.hypot(cx - px, cy - py)
                if d < best_d:
                    best_d = d
                    best_j = j
            if best_j >= 0:
                cx, cy, _w, _h = dets[best_j]
                if tr.has_vel and tr.speed > cw * 2.0:
                    dt = t - tr.points[-1][0]
                    step_v = math.hypot(cx - tr.points[-1][1], cy - tr.points[-1][2]) / max(dt, 1e-6)
                    if step_v < tr.speed * 0.25:
                        continue
                tr.add(t, cx, cy)
                used_det.add(best_j)

        for j, (cx, cy, _w, _h) in enumerate(dets):
            if j not in used_det:
                tracks.append(_Tracklet(t, cx, cy))

    # 2. 保留 >=2 点且在运动的短轨迹参与共线合并
    min_speed = cw * 2.0
    moving = [
        tr for tr in tracks
        if len(tr.points) >= 2 and tr.speed >= min_speed and tr.residual_rmse() <= cw * 0.40
    ]

    # 3. 合并被中央交叉遮挡打断的共线同速轨迹段
    moving.sort(key=lambda tr: tr.points[0][0])
    merged: List[_Tracklet] = []
    for tr in moving:
        matched_parent = None
        for m in merged:
            dv = math.hypot(tr.vx - m.vx, tr.vy - m.vy)
            if dv > max(cw * 1.8, m.speed * 0.28):
                continue
            t_mid = tr.points[0][0]
            mx, my = m.eval_at(t_mid)
            if math.hypot(tr.points[0][1] - mx, tr.points[0][2] - my) <= cw * 1.25:
                matched_parent = m
                break
        if matched_parent is not None:
            for pt in tr.points:
                matched_parent.points.append(pt)
            matched_parent.points.sort(key=lambda p: p[0])
            matched_parent._refit()
        else:
            merged.append(tr)

    # 合并后过滤掉极短噪声（2 点短轨已在 _match_segment 中收紧至 <=5° / <=0.30*cw，
    # 允许 0.55*cw 位移以兼容从己方手牌区上方飞出的短可见段如 己->下家）
    merged = [
        tr for tr in merged
        if len(tr.points) >= 3 or (
            len(tr.points) == 2
            and math.hypot(
                tr.points[-1][1] - tr.points[0][1],
                tr.points[-1][2] - tr.points[0][2],
            ) >= cw * 0.55
        )
    ]

    # 4. 30 条有向线段匹配 + 同牌去重
    labels = list(layout["seats"].keys())
    matched_items: List[Tuple[str, str, float, float, _Tracklet]] = []
    for tr in merged:
        m = _match_segment(tr, scaled["seats"], cw)
        if m is None:
            continue
        src, dst, perp, ang = m
        matched_items.append((src, dst, perp, ang, tr))

    # 同 (src, dst) 若有两条在时间上重合且外推位置接近（同一张牌被遮挡裂成两段），保留点数更多的一条
    matched_items.sort(key=lambda it: (-len(it[4].points), it[2]))
    deduped: List[Tuple[str, str, float, float, _Tracklet]] = []
    for item in matched_items:
        src, dst, _perp, _ang, tr = item
        is_dup = False
        for k_src, k_dst, _kp, _ka, k_tr in deduped:
            if k_src != src or k_dst != dst:
                continue
            t_mid = 0.5 * (tr.points[0][0] + tr.points[-1][0])
            px, py = tr.eval_at(t_mid)
            kx, ky = k_tr.eval_at(t_mid)
            if math.hypot(px - kx, py - ky) <= cw * 1.8:
                is_dup = True
                break
        if not is_dup:
            deduped.append(item)

    inv = 1.0 / scale
    has_templates = bool(_get_pool_templates())
    in_counts = {k: 0 for k in labels}
    out_counts = {k: 0 for k in labels}
    events: List[TransferEvent] = []
    for src, dst, perp, ang, tr in deduped:
        card_key, card_score = recognize_flying_card(work_frames, tr.points, cw, scaled["card_h"])
        # 有原生牌角模板时，必须能认出有效牌面（真飞牌置信度普遍 0.88~0.98），
        # 直接过滤交叉残影/UI 闪光导致的 [?] 伪轨迹
        if has_templates and not card_key:
            continue
        orig_pts = [(t, x * inv, y * inv) for t, x, y in tr.points]
        events.append(TransferEvent(
            src=src,
            dst=dst,
            points=orig_pts,
            vx=tr.vx * inv,
            vy=tr.vy * inv,
            seg_err=perp * inv,
            angle_deg=ang,
            card=card_key,
            card_score=card_score,
        ))
        out_counts[src] += 1
        in_counts[dst] += 1

    deltas = {k: in_counts[k] - out_counts[k] for k in labels}
    conserved = (sum(in_counts.values()) == sum(out_counts.values()))
    return TransferResult(
        events=events,
        in_counts=in_counts,
        out_counts=out_counts,
        deltas=deltas,
        conserved=conserved,
    )
