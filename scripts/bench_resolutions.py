"""多分辨率 / 多 DPI / 多比例自动化回归测试脚本。

基于真实录屏（默认 recordings/game_20261203_012152.mp4），剥离原微信标题栏后，
合成多种 Windows 常见分辨率、DPI 标题栏（亮色/深色）与黑边场景，对比验证：
  1. 视口检测误差（px）
  2. 阶段横幅分类一致率
  3. 己方手牌识别准确度（对比原生基线）
  4. 出牌池识别一致率
  5. 买3/进贡飞牌追踪一致率

用法：
  python scripts/bench_resolutions.py [video.mp4]
"""
import os
import sys
import time
from collections import Counter

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import ConfigManager
from app.transfer_tracker import DEFAULT_PC_LAYOUT, analyze_transfer_frames
from app.viewport import detect_content_viewport
from app.vision_engine import VisionEngine


def synthesize_window(
    canvas_bgr: np.ndarray,
    win_w: int,
    win_h: int,
    bar_h: int = 44,
    bar_dark: bool = False,
    pillarbox: bool = False,
):
    """把纯游戏画布合成到指定 Windows 客户区尺寸，模拟不同分辨率、DPI 标题栏与黑边。

    返回 (frame_bgr, (gt_vx, gt_vy, gt_vw, gt_vh))。
    """
    out = np.zeros((win_h, win_w, 3), dtype=np.uint8)
    # 1) 顶部 2px 浅灰边框 + 微信小游戏标题栏 + 1px 黑分隔线
    if bar_h > 0:
        if bar_dark:
            out[:bar_h, :] = (36, 36, 36)
            out[0:2, :] = (55, 55, 55)
            out[bar_h - 1, :] = (12, 12, 12)
        else:
            out[:bar_h, :] = (250, 252, 250)
            out[0:2, :] = (184, 187, 185)
            out[bar_h - 1, :] = (5, 10, 5)

    avail_h = max(1, win_h - bar_h)
    avail_w = win_w
    ch, cw = canvas_bgr.shape[:2]

    if pillarbox:
        scale = min(avail_w / float(cw), avail_h / float(ch))
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        vx = (avail_w - nw) // 2
        vy = bar_h + (avail_h - nh) // 2
    else:
        # 模拟普通窗口：按可用区等比适配（同比例窗口）或铺满
        nw, nh = avail_w, avail_h
        vx, vy = 0, bar_h

    interp = cv2.INTER_AREA if (nw < cw or nh < ch) else cv2.INTER_CUBIC
    resized = cv2.resize(canvas_bgr, (nw, nh), interpolation=interp)
    out[vy:vy + nh, vx:vx + nw] = resized
    return out, (vx, vy, nw, nh)


SCENARIOS = [
    # (name, win_w, win_h, bar_h, bar_dark, pillarbox)
    ("3:2_3000x2000_fullscreen", 3000, 2000, 0, False, True),
    ("4K_3840x2160_200dpi_pillar", 3840, 2160, 88, False, True),
    ("2K_2560x1440_125dpi_pillar", 2560, 1440, 55, False, True),
    ("1080p_1920x1080_100dpi_light", 1920, 1080, 44, False, True),
    ("1080p_1920x1080_100dpi_dark", 1920, 1080, 44, True, True),
    ("1080p_1920x1080_125dpi_fit", 1800, 1110, 55, False, False),
    ("900p_1600x900_100dpi_fit", 1500, 923, 44, False, False),
    ("768p_1366x768_100dpi_fit", 1240, 768, 44, False, False),
    ("720p_1280x720_100dpi_fit", 1160, 720, 44, False, False),
    ("small_960x620_150dpi_fit", 960, 620, 66, False, False),
]


def counter_match_ratio(base: Counter, test: Counter) -> tuple[int, int]:
    """返回 (重合张数, 基线总张数)。"""
    total = sum(base.values())
    if total == 0:
        return (0, 0) if sum(test.values()) == 0 else (0, sum(test.values()))
    common = sum((base & test).values())
    extra = sum((test - base).values())
    return common, total + extra


def main():
    video = sys.argv[1] if len(sys.argv) > 1 else "recordings/game_20261203_012152.mp4"
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        raise SystemExit("视频为空")

    cfg = ConfigManager()
    base_engine = VisionEngine(cfg)

    # 提取纯游戏画布（剥离原视频 89px 标题栏）
    vp0 = detect_content_viewport(frames[0])
    print(f"基准视频: {video} ({len(frames)} 帧, {frames[0].shape[1]}x{frames[0].shape[0]})")
    print(f"基准画布: ({vp0.x},{vp0.y}) {vp0.w}x{vp0.h}")

    canvases = [f[vp0.y:vp0.y + vp0.h, vp0.x:vp0.x + vp0.w] for f in frames]
    # 选取手牌清晰帧（末尾帧）
    hand_idx = len(frames) - 1
    base_hand = base_engine.recognize_hand(frames[hand_idx])
    base_phases = [base_engine.classify_phase_frame(f) for f in frames]
    base_pools = base_engine.read_pools(frames[hand_idx])
    ts_frames = [(i / fps, frames[i]) for i in range(len(frames))]
    base_tr = analyze_transfer_frames(frames[0], ts_frames, DEFAULT_PC_LAYOUT)

    print(f"原生基线: 手牌={sum(base_hand.values())}张 | "
          f"飞牌={len(base_tr.events)}张 deltas={base_tr.deltas} | "
          f"池子={ {k: dict(v) for k, v in base_pools.items() if v} }")
    print("=" * 104)
    print(f"{'场景':<30} | {'视口误差':<8} | {'手牌准确':<12} | {'阶段一致':<8} | {'飞牌一致':<10} | {'池子':<8}")
    print("-" * 104)

    all_ok = True
    for name, ww, wh, bar_h, bar_dark, pillar in SCENARIOS:
        eng = VisionEngine(cfg)
        syn_frames = []
        gt_vp = None
        for c in canvases:
            sf, g = synthesize_window(c, ww, wh, bar_h=bar_h, bar_dark=bar_dark, pillarbox=pillar)
            syn_frames.append(sf)
            gt_vp = g

        # 1. 视口检测误差
        det_vp = detect_content_viewport(syn_frames[hand_idx])
        vp_err = max(
            abs(det_vp.x - gt_vp[0]),
            abs(det_vp.y - gt_vp[1]),
            abs(det_vp.w - gt_vp[2]),
            abs(det_vp.h - gt_vp[3]),
        )

        # 2. 手牌识别
        hand = eng.recognize_hand(syn_frames[hand_idx])
        h_common, h_denom = counter_match_ratio(base_hand, hand)
        h_pct = 100.0 * h_common / max(1, h_denom)

        # 3. 阶段横幅一致率
        phases = [eng.classify_phase_frame(f) for f in syn_frames]
        p_ok = sum(1 for a, b in zip(base_phases, phases) if a == b)
        p_pct = 100.0 * p_ok / len(base_phases)

        # 4. 飞牌追踪一致率
        syn_ts = [(i / fps, syn_frames[i]) for i in range(len(syn_frames))]
        tr = analyze_transfer_frames(syn_frames[0], syn_ts, DEFAULT_PC_LAYOUT)
        tr_ok = (tr.deltas == base_tr.deltas)

        # 5. 出牌池
        pools = eng.read_pools(syn_frames[hand_idx])
        pool_ok = all(pools.get(k, Counter()) == v for k, v in base_pools.items())

        if vp_err > 2 or h_pct < 95.0 or p_pct < 95.0 or not tr_ok or not pool_ok:
            all_ok = False

        print(f"{name:<30} | {vp_err:>4d}px   | {sum(hand.values()):>2d}/{sum(base_hand.values()):<2d} ({h_pct:5.1f}%) | "
              f"{p_pct:6.1f}%  | {'PASS' if tr_ok else 'DIFF':<4} ({len(tr.events):>2d}张) | {'PASS' if pool_ok else 'DIFF'}")

    print("=" * 104)
    print("综合结果:", "全部通过" if all_ok else "存在差异项，请检查上方明细")


if __name__ == "__main__":
    main()
