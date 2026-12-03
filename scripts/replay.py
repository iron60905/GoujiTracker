"""视频回放回测：python scripts/replay.py <video.mp4> [--show] [--hand] [--skip N] [--max N]

对实盘录制（录屏按钮/F9）的 mp4 跑完整识别流水线：
  手牌（可选） + 出牌池读牌 → 去抖差分 → 规则引擎（压牌校验 + 自动纠错）
按帧打印事件日志，便于不开游戏快速回测识别与规则逻辑。

用法：
  python scripts/replay.py recordings/game_xxx.mp4            快速日志（只池子+规则）
  python scripts/replay.py recordings/game_xxx.mp4 --hand      同时识别手牌（较慢）
  python scripts/replay.py recordings/game_xxx.mp4 --show      可视化逐帧回放
      --show 下按键：Space 暂停/继续，→ 单帧前进（暂停时），Q/Esc 退出
  python scripts/replay.py recordings/game_xxx.mp4 --skip 200  跳过开头（锁定前画面）
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import sys
from collections import Counter

import cv2

from app.config import ConfigManager
from app.game_state import GameStateManager, Phase
from app.rule_engine import RoundEngine
from app.vision_engine import PhaseGate, VisionEngine


def parse_args():
    ap = argparse.ArgumentParser(description="视频回放回测：跑完整识别流水线")
    ap.add_argument("video", help="录制的 mp4 路径")
    ap.add_argument("--show", action="store_true", help="可视化逐帧回放")
    ap.add_argument("--hand", action="store_true", help="同时识别手牌（默认只池子+规则）")
    ap.add_argument("--skip", type=int, default=0, help="跳过开头 N 帧（锁定前画面）")
    ap.add_argument("--max", type=int, default=0, help="最多处理帧数（0=全部）")
    ap.add_argument("--quiet", action="store_true", help="只打印有变化/异常的帧")
    return ap.parse_args()


def fmt_hand(hand, config):
    """手牌 Counter 格式化成"张数：牌型×张数…"（按 row_order 从大到小）。"""
    display = config.display_names
    parts = []
    for key in config.row_order:
        v = hand.get(key, 0)
        if v:
            parts.append(f"{display.get(key, key)}×{v}")
    return f"{sum(hand.values())}张：" + " ".join(parts)


def draw_overlay(frame, ve, pools, rule_engine, idx, hand=None, gated=False):
    """画池子框、识别结果与规则状态，返回标注后的帧。"""
    out = frame.copy()
    cfg = ve.config.data
    rois = cfg.get("roi", {}).get("played_pools", {}) or {}
    display = ve.config.display_names
    h, w = out.shape[:2]
    vp = ve.get_viewport_for_size(w, h, frame=frame)
    for label, roi in rois.items():
        if not roi or not roi.get("w"):
            continue
        r = ve._scale_roi_for_size(roi, w, h, key=label, vp=vp)
        x0, y0 = r["x"], r["y"]
        x1, y1 = x0 + r["w"], y0 + r["h"]
        cv2.rectangle(out, (x0, y0), (x1, y1), (60, 160, 60), 1)
        cnt = pools.get(label, Counter())
        if cnt:
            text = " ".join(f"{display.get(k, k)}x{v}" for k, v in cnt.items())
            cv2.putText(out, f"{label}: {text}", (x0, max(10, y0 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 220, 60), 1)
    if hand is not None:
        text = f"手牌 {sum(hand.values())}张"
        cv2.putText(out, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 220, 255), 2)
    re = rule_engine
    if re is not None and re.on_table:
        p, c = re.on_table
        top = f"桌面:{p} " + " ".join(f"{display.get(k, k)}x{v}" for k, v in c.items())
    else:
        top = "桌面:空"
    info = f"[{idx}] {top} 第{re.round_no}轮·第{re.hand_no}手" if re else f"[{idx}]"
    if gated:
        info += " [门控]"
    cv2.putText(out, info, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 120), 1)
    return out


def main():
    args = parse_args()
    config = ConfigManager()
    engine = VisionEngine(config)
    state = GameStateManager(config)
    state.phase = Phase.GAME
    rule = RoundEngine(state, config, engine=engine, lock=None)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"无法打开视频：{args.video}")
        sys.exit(1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    import time as _time
    _t0 = _time.time()
    print(f"回放 {args.video}（{total} 帧，{fps:.0f}fps）")
    if args.skip:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.skip)

    idx = 0
    handled = 0
    hand_last = None
    hand_first = None
    counts = {"play": 0, "rollback": 0, "warn": 0, "clear": 0}
    events = []  # (frame, text)
    gate = PhaseGate(config)
    counts["gate_enter"] = 0
    counts["gate_exit"] = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if args.max and idx > args.max:
            break

        # 阶段门控：深色横幅（发牌中/等待买3买4/进贡）期间暂停识别
        phase = engine.classify_phase_frame(frame)
        res = gate.update(phase)
        if res == "enter":
            counts["gate_enter"] += 1
            # 发牌横幅 = 新一轮：重置池子基线 + 规则层重置桌面（与实盘 main.py 一致）
            engine.reset_pool_baselines()
            rule.on_round_clear()
            counts["clear"] += 1
            if not args.quiet:
                print(f"[帧 {idx}] [阶段] 检测到深色横幅，新一轮发牌，暂停出牌识别")
        elif res == "exit_warm":
            counts["gate_exit"] += 1
            pools_now = engine.read_pools(frame)
            engine.warm(pools_now)
            if not args.quiet:
                print(f"[帧 {idx}] [阶段] 横幅结束，恢复出牌识别并重置池子基线")
        elif res == "exit_noop":
            counts["gate_exit"] += 1
            if not args.quiet:
                print(f"[帧 {idx}] [阶段] 横幅结束，恢复出牌识别（保留基线）")

        pools = {}
        if not gate.gated:
            pools = engine.read_pools(frame)
            new, _cleared, _all_cleared = engine.diff_pools(pools)
            for label, cards in new.items():
                handled += 1
                ev = rule.play(label, cards, "vision")
                if ev:
                    line = f"[帧 {idx}] {ev}"
                    events.append((idx, ev))
                    if not args.quiet:
                        print(line)
                    if "回滚" in ev:
                        counts["rollback"] += 1
                    elif "警告" in ev or "标红" in ev:
                        counts["warn"] += 1
                    else:
                        counts["play"] += 1

        if args.hand:
            hand = engine.recognize_hand(frame, 0, 0)
            if hand != hand_last:
                if hand_last is not None and not args.quiet:
                    rng = f"[帧 {hand_first}-{idx-1}]"
                    print(f"{rng} 手牌 {fmt_hand(hand_last, config)}")
                hand_last = hand
                hand_first = idx

        if args.show:
            disp = draw_overlay(frame, engine, pools, rule, idx,
                                hand=hand_last, gated=gate.gated)
            cv2.imshow("回放", disp)
            k = cv2.waitKey(1)
            if k in (ord("q"), 27):
                break
            if k == ord(" "):
                paused = True
                while paused:
                    k2 = cv2.waitKey(0)
                    if k2 in (ord("q"), 27):
                        sys.exit(0)
                    if k2 == ord(" "):
                        paused = False
                    # 右箭头(2555904) 单帧前进
                    if k2 == 2555904:
                        break

    cap.release()
    if args.show:
        cv2.destroyAllWindows()

    if args.hand and hand_last is not None and not args.quiet:
        print(f"[帧 {hand_first}-{idx}] 手牌 {fmt_hand(hand_last, config)}")

    # 汇总
    print("\n" + "=" * 46)
    print("回放总结")
    print(f"  耗时：{_time.time() - _t0:.1f}s")
    print(f"  帧数：{idx}（跳过{args.skip}，{total} 帧共约 {total/fps:.0f}s @{fps:.0f}fps）" if fps else f"  帧数：{idx}")
    print(f"  处理出牌：{handled}（领头/压住 {counts['play']}，回滚 {counts['rollback']}，标红/警告 {counts['warn']}）")
    print(f"  新一轮清空：{counts['clear']} 次")
    print(f"  阶段门控：进入 {counts['gate_enter']} 次，退出 {counts['gate_exit']} 次")
    if events:
        bad = [e for e in events if "回滚" in e[1] or "警告" in e[1]]
        if bad:
            print("\n  异常事件：")
            for f, ev in bad:
                print(f"    [帧 {f}] {ev}")


if __name__ == "__main__":
    main()
