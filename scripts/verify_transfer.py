"""离线验证脚本：在录屏视频上测试买3/买4/进贡飞牌来源追踪与手牌数修正。

用法：
    python scripts/verify_transfer.py <video.mp4> [--layout pc|mobile] [--out debug.png]
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.transfer_tracker import (
    DEFAULT_MOBILE_LAYOUT,
    DEFAULT_PC_LAYOUT,
    _scale_layout,
    analyze_transfer_frames,
)


def draw_debug(bg_frame, result, layout, out_path):
    vis = bg_frame.copy()
    H, W = vis.shape[:2]
    scaled = _scale_layout(layout, W, H)

    for label, info in scaled["seats"].items():
        lx, ly = int(info["launch"][0]), int(info["launch"][1])
        dx, dy = int(info["land"][0]), int(info["land"][1])
        cv2.circle(vis, (lx, ly), 14, (0, 255, 255), 2)
        if (lx, ly) != (dx, dy):
            cv2.circle(vis, (dx, dy), 14, (255, 200, 0), 2)

    palette = [
        (0, 255, 0), (0, 165, 255), (255, 100, 255),
        (255, 255, 0), (100, 200, 255), (120, 255, 180),
    ]
    for i, ev in enumerate(result.events):
        color = palette[i % len(palette)]
        pts = [(int(x), int(y)) for _t, x, y in ev.points]
        for p in pts:
            cv2.circle(vis, p, 5, color, -1)
        if len(pts) >= 2:
            cv2.polylines(vis, [np.array(pts, dtype=np.int32)], False, color, 2)
        sx, sy = scaled["seats"][ev.src]["launch"]
        dx, dy = scaled["seats"][ev.dst]["land"]
        cv2.arrowedLine(vis, (int(sx), int(sy)), (int(dx), int(dy)), color, 3, tipLength=0.04)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ok, buf = cv2.imencode(".png", vis)
    if ok:
        buf.tofile(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="录屏视频路径 (.mp4)")
    ap.add_argument("--layout", choices=["pc", "mobile"], default="pc", help="布局预设（默认 pc）")
    ap.add_argument("--bg-sec", type=float, default=0.0, help="空桌背景帧时刻（秒，默认 0）")
    ap.add_argument("--start-sec", type=float, default=0.0, help="开始追踪时刻（秒）")
    ap.add_argument("--end-sec", type=float, default=999.0, help="结束追踪时刻（秒）")
    ap.add_argument("--fps", type=float, default=0.0, help="模拟降采样帧率（0 表示原帧率）")
    ap.add_argument("--out", default="", help="输出可视化标注图路径")
    args = ap.parse_args()

    layout = DEFAULT_PC_LAYOUT if args.layout == "pc" else DEFAULT_MOBILE_LAYOUT
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频: {args.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    step = max(1, int(round(src_fps / args.fps))) if args.fps > 0 else 1

    bg_frame = None
    frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / src_fps
        if bg_frame is None and t >= args.bg_sec:
            bg_frame = frame.copy()
        if args.start_sec <= t <= args.end_sec and (idx % step == 0):
            frames.append((t, frame))
        idx += 1
    cap.release()

    if bg_frame is None:
        raise SystemExit("未读取到背景帧，请检查 --bg-sec")

    t0 = time.perf_counter()
    res = analyze_transfer_frames(bg_frame, frames, layout)
    dt_ms = (time.perf_counter() - t0) * 1000
    print(f"采样帧数: {len(frames)} (约 {src_fps / step:.1f} fps) | 耗时: {dt_ms:.0f}ms | 检出飞牌: {len(res.events)} 张 | 守恒校验: {'通过' if res.conserved else '失败'}")
    print("-" * 72)
    for i, ev in enumerate(res.events, 1):
        card_tag = f"[{ev.card}@{ev.card_score:.2f}]" if ev.card else "[?]"
        print(
            f"  #{i}: {ev.src:<4} -> {ev.dst:<4} {card_tag:<10} | 点数={len(ev.points):2d} | "
            f"夹角={ev.angle_deg:4.1f}° | 线段误差={ev.seg_err:4.1f}px"
        )
    print("-" * 72)
    print("各座位手牌数修正（默认基准 52 张）：")
    for seat in layout["seats"]:
        inc = res.in_counts[seat]
        outc = res.out_counts[seat]
        d = res.deltas[seat]
        print(f"  {seat:<4}: 收 {inc} / 出 {outc} -> 净变化 {d:+d} -> 修正后 {52 + d} 张")

    if args.out:
        draw_debug(bg_frame, res, layout, args.out)
        print(f"\n可视化轨迹图已保存: {args.out}")


if __name__ == "__main__":
    main()
