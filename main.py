"""桌面图像统计工具 - 主程序。

运行：python main.py

流程：加载配置 → 初始化 6 人状态机 → 打开数据面板与控制台 → 启动视觉轮询 → 进入 Tk 主循环。

视觉引擎接入（第二阶段）：
  - 锁定开局（F6 / 控制台按钮）时扫描“己”的手牌区覆盖真实手牌，并预热出牌池基线
  - 正式出牌阶段后台线程每 poll_interval_ms 只抓 5 个对手出牌池的小区域并做差分，
    检测到新牌后经队列回传主线程更新面板（避免游戏渲染时大区域抓屏卡顿阻塞 UI）
"""
import queue
import sys
import threading
import time
import tkinter as tk
import traceback
from collections import Counter, deque

import cv2
import tkinter.font as tkfont

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from app.applog import setup as setup_logging
from app.config import ConfigManager
from app.game_state import GameStateManager, Phase
from app.license import get_license_manager
from app.paths import APP_NAME, IS_FROZEN
from app.pool_stream import PoolStreamTracker
from app.recorder import ScreenRecorder
from app.rule_engine import RoundEngine
from app.training_samples import PoolSampleCollector
from app.transfer_tracker import DEFAULT_PC_LAYOUT, analyze_transfer_frames
from app.ui_dashboard import DashboardUI
from app.ui_scale import (
    apply_scale, configure, fsize, get_monitor_work_rect,
    get_window_scale, is_manual_scale, on_scale_change, sp, ui_scale,
)
from app.ui_theme import BG_APP, BG_PANEL, BORDER_GOLD, build_custom_titlebar
from app.vision_engine import PhaseGate, VisionEngine

class VisionTracker:
    """把视觉引擎接到主循环：后台线程抓池子差分，主线程应用出牌。"""

    def __init__(self, root, config, state, engine, rule_engine=None, lock=None, parent=None, license_mgr=None):
        self.root = root
        self.config = config
        self.state = state
        self.engine = engine
        self.rule_engine = rule_engine   # 规则层（校验 + 自动纠错），可 None
        self._win = parent               # 可见主窗口（保留引用，备用）
        self._controls = None            # 锁定结果非模态提示目标（main() 组装时注入）
        self._license_mgr = license_mgr if license_mgr is not None else get_license_manager()
        self._locking = False            # 扫描/锁定流程进行中标志（防重复点击）
        self._lock_gen = 0               # 扫描代次号（停止/重置后用于丢弃旧线程在途结果）
        self._cancel_lock = threading.Event()
        self._last_transfer_deltas = None  # 最近一局买3/买4/进贡推算出的各座位净变化
        self._interval = int(config.data.get("poll_interval_ms", 500))
        self._q = queue.Queue()          # 视觉线程 → 主线程 的出牌/清空事件
        self._lock = lock or threading.Lock()  # 串行化抓屏 + 基线读写（mss 非线程安全）
        self._stop = False
        # 流式池子调度（抓取/识别解耦，默认启用）：config.pool_stream.enabled=false
        # 时回退旧的 _loop 同步轮询，便于实盘 A/B 对比
        self._stream = PoolStreamTracker(
            config, engine, self._lock,
            on_event=lambda kind, label, cards: self._q.put((kind, label, cards)),
            is_locking=lambda: self._locking,
            is_game=lambda: self.state.phase == Phase.GAME and self._license_mgr.guard_check())

    def start(self):
        if self._stream.enabled:
            self._stream.start()
        else:
            threading.Thread(target=self._loop, daemon=True).start()
        self.root.after(100, self._drain)

    @property
    def is_scanning(self) -> bool:
        return self._locking

    def stop(self):
        self._stop = True
        self._cancel_lock.set()
        self._stream.stop()

    def stop_scanning(self):
        """停止当前的【发牌中】横幅扫描，并作废在途扫描/校准结果。"""
        self._lock_gen += 1
        self._cancel_lock.set()
        was_locking = self._locking
        self._locking = False
        if was_locking:
            print("[锁定] 已停止扫描")

    def _loop(self):
        """旧同步轮询循环（pool_stream.enabled=false 时启用）。

        牌局中不做阶段识别（2026-08-08 实盘决定）：只在 GAME 阶段抓池子、
        去抖差分后入队。轮次切换由【锁定开局 F6】流程管理。
        """
        while not self._stop:
            # 锁定线程已经在独立检测阶段并抓取基线；此时暂停常规
            # 视觉循环，避免两个线程抢 mss/共享锁，导致 Tk 主线程在
            # _lock_apply 阶段等锁而假死。
            if self._locking:
                time.sleep(self._interval / 1000)
                continue
            if self.state.phase == Phase.GAME and self._license_mgr.guard_check():
                try:
                    # 窗口枚举放锁外（防挂起窗口阻塞枚举时占锁卡 UI）
                    self.engine.refresh_window_cache()
                    with self._lock:
                        regions = self.engine.grab_pool_regions()
                    if regions is not None:
                        current, ready_labels = self.engine.recognize_pool_regions(
                            regions, update_last=False, settle=True)
                        with self._lock:
                            self.engine.last_pool = current
                            ready = {label: current[label] for label in ready_labels}
                            new, cleared, _ = self.engine.diff_pools(ready)
                    else:
                        with self._lock:
                            current, _ = self.engine.grab_pools_direct()
                            new, cleared, _ = self.engine.diff_pools(current)
                    for label in cleared:
                        self._q.put(("pool_clear", label, None))
                    for label, cards in new.items():
                        self._q.put(("play", label, dict(cards)))
                except Exception as e:
                    print(f"[视觉轮询] {e}")
            time.sleep(self._interval / 1000)

    def _grab_baseline_pools(self):
        """锁定基线：池子抓取短持锁，识别放锁外（识别纯 CPU、不碰 mss）。

        冷基线识别 ~1.5s，若整段都在锁内，会与录屏/视觉线程互相抢锁，主线程
        `_drain` 应用锁定时可能长期拿不到锁而卡死 UI。锁外识别安全：锁定流程中
        phase 仍是 TRANSFER，视觉轮询线程只做阶段检测、不抓池子，不会与本线程
        竞争 _read_cache。窗口未命中时回退整帧路径（整帧抓取必须在锁内）。
        """
        with self._lock:
            regions = self.engine.grab_pool_regions()
        if regions is not None:
            return self.engine.recognize_pool_regions(regions)[0]
        with self._lock:
            current, _ = self.engine.grab_pools_direct()
        return current

    def _recover_from_occlusion(self):
        """遮挡消失后重新预热基线（后台线程），完成后恢复抓取。

        遮挡期间画面可能已变化（有人出牌），不能把遮挡前后的差异当成新出牌；
        把当前画面 warm 成基线，再让抓取线程从新基线继续。抓取线程在此期间
        保持 recovering 状态暂停，直到这里调用 finish_recover()。
        """
        try:
            self.engine.refresh_window_cache()
            baseline = self._grab_baseline_pools()
            self.engine.warm(baseline)
            self._stream.reset()
            print("[视觉] 遮挡恢复：基线已重新预热")
        except Exception as e:
            print(f"[视觉] 遮挡恢复预热失败: {e}")
        finally:
            self._stream.finish_recover()
            self._q.put(("occluded_done", None, None))

    def _drain(self):
        """主线程：把后台检测到的出牌/清空应用到规则层并刷新面板。

        任何单条异常都不允许杀死本循环（否则 after 不再重调度、后台事件
        永久积压导致锁定流程挂死）；坏条目直接跳过并留日志。
        """
        if self._stop:
            return
        try:
            while True:
                try:
                    item = self._q.get_nowait()
                except queue.Empty:
                    break
                if not isinstance(item, (tuple, list)) or len(item) != 3:
                    print(f"[视觉] 忽略异常队列项: {item!r}")
                    continue
                kind, label, cards = item
                try:
                    if kind == "play":
                        if self._license_mgr is not None and not self._license_mgr.guard_check():
                            continue
                        if self.rule_engine is not None:
                            event = self.rule_engine.play(label, cards, "vision")
                            if event:
                                print(f"[视觉] {event}")
                        else:
                            self.state.play(label, cards)
                            print(f"[视觉] {label} 打出 {cards}")
                    elif kind == "clear":
                        if self.rule_engine is not None:
                            self.rule_engine.on_round_clear()
                        print("[视觉] 新一轮发牌，桌面已清空")
                    elif kind == "pool_clear":
                        if self.rule_engine is not None:
                            event = self.rule_engine.on_pool_cleared(label)
                            if event:
                                print(f"[视觉] {event}")
                    elif kind == "scan_banner":
                        if label == self._lock_gen and self._controls is not None:
                            self._controls.set_scanning(True, banner_seen=True)
                    elif kind == "lock":
                        # 锁定结果：后台线程只抓屏识别，状态应用必须回到主线程做
                        # cards 槽位携带 gen（停止/重置后丢弃过期扫描结果）
                        if cards is not None and cards != self._lock_gen:
                            continue
                        try:
                            self._lock_apply(label)
                        except Exception as e:
                            print(f"[锁定应用失败] {e}")
                        finally:
                            # 基线和 UI 状态全部应用完成后，再恢复常规视觉线程。
                            self._locking = False
                            if self._controls is not None:
                                self._controls.set_scanning(False)
                    elif kind == "hand_calibrated":
                        # 新局快速锁定后，异步手牌扫描完成回传校准（不阻塞开局第一手识别）
                        if isinstance(label, tuple) and len(label) == 2:
                            gen, h_roi = label
                            if gen != self._lock_gen:
                                continue
                        else:
                            h_roi = label
                        self._apply_async_hand(h_roi, cards)
                    elif kind == "transfer_deltas":
                        # 买3/买4/进贡飞牌追踪后台分析完成，应用 6 人初始总牌数修正
                        if label != self._lock_gen:
                            continue
                        self._apply_transfer_result(cards)
                    elif kind == "occluded":
                        # 游戏窗口被遮挡：抓取线程已暂停，这里只提示
                        names = ", ".join((cards or [])[:3]) if cards else ""
                        if self._controls is not None:
                            self._controls.show_occluded(True, names)
                    elif kind == "occluded_done":
                        if self._controls is not None:
                            self._controls.show_occluded(False, "")
                    elif kind == "occluded_clear":
                        # 遮挡消失：后台重新预热基线（把当前画面设为基线），
                        # 完成后恢复抓取。预热是抓屏+识别，放后台线程避免卡 UI。
                        threading.Thread(
                            target=self._recover_from_occlusion, daemon=True).start()
                    else:
                        print(f"[视觉] 未知事件类型: {kind}")
                except Exception as e:
                    # 进贡未录等占位不足——记下日志，别让一次失败中断
                    print(f"[扣牌失败 {label}] {e}")
        finally:
            try:
                self.root.after(100, self._drain)
            except tk.TclError:
                pass  # 主窗口已关闭，root 已销毁

    def lock_and_calibrate(self):
        """开始扫描并锁定开局：后台持续扫描【发牌中】横幅，直到开局或手动停止。"""
        if self._license_mgr is not None and not self._license_mgr.guard_check():
            print("[授权] 授权已失效，已阻止扫描")
            if self._controls is not None:
                self._controls.set_idle_status("授权已失效 · 请重启激活")
            return
        if self._locking:
            print("[锁定] 正在扫描等待牌局开始…（请勿重复点击）")
            return
        self._locking = True
        self._lock_gen += 1
        self._last_transfer_deltas = None
        gen = self._lock_gen
        cancel_ev = threading.Event()
        self._cancel_lock = cancel_ev
        print("[锁定] 开始扫描【发牌中】横幅…")
        threading.Thread(target=self._lock_work, args=(gen, cancel_ev), daemon=True).start()

    def _lock_work(self, gen=None, cancel_ev=None):
        """后台线程：分阶段等待牌局开始后锁定（阶段识别为主路径）。

        锚点1：持续扫描直到检测到【发牌中】等深色横幅 → 牌局开始（默认不超时，手动停止才退出）；
        锚点2：横幅结束（买3/进贡完成）→ 牌型稳定，此刻锁才准。
        阶段状态机（PhaseGate）是后续多阶段玩法（发牌/买3买4/进贡）的扩展点，
        保持为主路径；手牌兜底只是横幅漏检时的应急（lock_hand_fallback=true
        时启用，连续两次检查张数不变才锁，可配置关闭）。
        中途锁定（牌局已在出牌）→ 开局前先抓一次手牌，可见则直接锁定。
        """
        if gen is None:
            gen = self._lock_gen
        if cancel_ev is None:
            cancel_ev = self._cancel_lock
        result = {"cards": Counter(), "hand_roi": None, "baseline": None,
                  "error": None, "timeout": False, "cancelled": False}
        try:
            roi = self.config.data.get("roi", {}).get("hand_region_self")
            result["hand_roi"] = roi
            expected = self._expected_hand_size()
            gate = PhaseGate(self.config)          # 锁定流程专用状态机
            # 诊断：打印实际游戏窗口尺寸与客户端类型，核对 ROI 是否随窗口缩放对准
            try:
                m = self.engine.find_game_window_match()
                if m is not None:
                    self.engine.active_client = m
                    _cx, _cy, w, h = self.engine.window_client_rect(m.render_hwnd)
                    ref = self.config.data.get("roi_reference_size") or {}
                    child_tag = f" [子窗 {m.render_cls}]" if m.render_hwnd != m.top_hwnd else ""
                    print(f"[锁定] 客户端 {m.profile.name}({m.profile.id}){child_tag} "
                          f"画面区 {w}x{h}（ROI 参考 {ref.get('w','?')}x{ref.get('h','?')}）")
            except Exception:
                pass
            if self._stop or cancel_ev.is_set():
                result["cancelled"] = True
                return
            # 中途锁定：开局前先抓一次手牌，牌局早已开始（手牌可见）则直接锁定
            if roi and roi.get("w"):
                self.engine.refresh_window_cache()
                with self._lock:
                    frame, (ox, oy) = self.engine.grab_game()
                if self._stop or cancel_ev.is_set():
                    result["cancelled"] = True
                    return
                cards = self.engine.recognize_hand(frame, ox, oy)
                if sum(cards.values()) >= expected - 8:
                    print("[锁定] 牌局已在出牌（手牌可见），直接锁定…")
                    result["cards"] = cards
                    result["baseline"] = self._grab_baseline_pools()
                    if not (self._stop or cancel_ev.is_set()):
                        self._q.put(("lock", result, gen))
                    return
            wait_s = self._lock_wait()
            deadline = (time.time() + wait_s) if wait_s and wait_s > 0 else None
            post_deadline = None                        # 锚点2 等待时长（横幅出现后起算）
            banner_seen = False
            last_print = 0.0
            last_phase_log = 0.0
            last_logged_phase = None
            last_hand_check = time.time()               # 手牌兜底检查：每 ~1.5s 一次
            hand_total = None                           # 上次手牌总数（稳定确认用）
            diag_phase = "play"                         # 诊断：横幅类型变化时打印一次
            # 买3/买4/进贡飞牌追踪缓存（门控期内以 ~20fps 缓存缩放后的桌面帧）
            tt_cfg = self.config.data.get("transfer_tracker") or {}
            tt_enabled = bool(tt_cfg.get("enabled", True))
            tt_fps = max(5, min(30, int(tt_cfg.get("fps", 20))))
            tt_interval = 1.0 / tt_fps
            tt_max_buf_s = max(2.0, float(tt_cfg.get("max_buffer_s", 8.0)))
            tt_work_w = int(tt_cfg.get("work_width", 960))
            tt_layout = tt_cfg if tt_cfg.get("seats") else DEFAULT_PC_LAYOUT
            tt_bg = None
            tt_frames = deque()
            last_gate_t = 0.0

            def _shrink_tt(fr):
                if fr is None or not fr.size:
                    return None
                h0, w0 = fr.shape[:2]
                if tt_work_w and w0 > tt_work_w:
                    h1 = int(round(h0 * (tt_work_w / float(w0))))
                    return cv2.resize(fr, (tt_work_w, h1), interpolation=cv2.INTER_NEAREST)
                return fr.copy()

            while True:
                if self._stop or cancel_ev.is_set():
                    result["cancelled"] = True
                    return
                if banner_seen:
                    if post_deadline is not None and time.time() >= post_deadline:
                        print("[锁定] 等待买3/进贡结束超时，按当前牌局状态锁定…")
                        break
                elif deadline is not None and time.time() >= deadline:
                    result["timeout"] = True
                    self._q.put(("lock", result, gen))
                    return
                self.engine.refresh_window_cache()
                now = time.time()
                if banner_seen and tt_enabled:
                    t_loop = time.perf_counter()
                    with self._lock:
                        full_fr, (fox, foy) = self.engine.grab_game()
                    small = _shrink_tt(full_fr)
                    if small is not None:
                        if tt_bg is None:
                            tt_bg = small
                        else:
                            tt_frames.append((now, small))
                            cutoff = now - tt_max_buf_s
                            while tt_frames and tt_frames[0][0] < cutoff:
                                tt_frames.popleft()
                    # PhaseGate 保持原有 ~100ms 节拍更新，避免 20fps 改变退出防抖时长
                    if now - last_gate_t >= 0.095:
                        last_gate_t = now
                        if full_fr is not None and full_fr.size:
                            pd = self.config.data.get("phase_detector") or {}
                            c_roi = pd.get("center_roi") or {"x": 760, "y": 425, "w": 420, "h": 90}
                            sub = self.engine.crop_roi(full_fr, fox, foy, c_roi, key="phase_center")
                            phase = self.engine.classify_phase_crop(sub)
                            gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) if (sub is not None and sub.size) else None
                            diag = f"mean={gray.mean():.0f}/std={gray.std():.0f}" if gray is not None else "无画面"
                        else:
                            phase = "play"
                            diag = "无画面"
                        if phase != last_logged_phase or now - last_phase_log >= 10.0:
                            last_logged_phase = phase
                            last_phase_log = now
                            print(f"[锁定] 相位轮询 {phase}（{diag}）")
                        gate.update(phase)
                        if not gate.gated:
                            print("[锁定] 买3/进贡结束，牌型稳定，开始锁定…")
                            break
                    # 按固定节拍扣除抓屏耗时，确保实测接近 20fps（不再在 60ms 抓屏后再盲睡 50ms）
                    rem = tt_interval - (time.perf_counter() - t_loop)
                    if cancel_ev.wait(max(0.005, rem)):
                        result["cancelled"] = True
                        return
                    continue

                with self._lock:
                    sub = self.engine._grab_phase_region()
                    if sub is not None and sub.size:
                        phase = self.engine.classify_phase_crop(sub)
                        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
                        diag = f"mean={gray.mean():.0f}/std={gray.std():.0f}"
                    else:
                        phase = "play"
                        diag = "无画面"
                now = time.time()
                if banner_seen or phase != last_logged_phase or now - last_phase_log >= 10.0:
                    last_logged_phase = phase
                    last_phase_log = now
                    print(f"[锁定] 相位轮询 {phase}（{diag}）")
                gate.update(phase)
                if gate.gated:
                    if not banner_seen:
                        banner_seen = True
                        last_gate_t = now
                        post_deadline = time.time() + self._post_banner_wait()
                        self._q.put(("scan_banner", gen, None))
                        print("[锁定] 检测到牌局开始（发牌中横幅），等待买3/进贡结束…")
                        if tt_enabled:
                            with self._lock:
                                bg0, _ = self.engine.grab_game()
                            tt_bg = _shrink_tt(bg0)
                elif banner_seen:
                    # 锚点2：横幅结束 = 买3/进贡结束，牌型稳定
                    print("[锁定] 买3/进贡结束，牌型稳定，开始锁定…")
                    break
                else:
                    # 无横幅：大厅等待开局
                    if phase == "play":
                        diag_phase = "play"
                    elif phase != diag_phase:
                        diag_phase = phase
                        print(f"[锁定] 中央区检测到横幅类型: {phase}（未达门控阈值）")
                    hand_fallback = bool(self.config.data.get(
                        "lock_hand_fallback", True))
                    if (hand_fallback and roi and roi.get("w")
                            and now - last_hand_check >= 1.5):
                        # 应急兜底（可配置关闭）：横幅漏检但手牌已稳定可见
                        last_hand_check = now
                        self.engine.refresh_window_cache()
                        with self._lock:
                            frame, (ox, oy) = self.engine.grab_game()
                        if self._stop or cancel_ev.is_set():
                            result["cancelled"] = True
                            return
                        cards = self.engine.recognize_hand(frame, ox, oy)
                        total = sum(cards.values())
                        if total >= expected - 8:
                            if hand_total == total:
                                print(f"[锁定] 手牌已稳定可见（{total} 张），"
                                      f"按当前状态锁定…")
                                result["cards"] = cards
                                result["baseline"] = self._grab_baseline_pools()
                                if not (self._stop or cancel_ev.is_set()):
                                    self._q.put(("lock", result, gen))
                                return
                            hand_total = total
                            print(f"[锁定] 手牌已可见（{total} 张），"
                                  f"等待下一次确认稳定…")
                        else:
                            hand_total = None
                    if now - last_print >= 10.0:
                        last_print = now
                        print("[锁定] 扫描中：等待【发牌中】横幅…")
                # 已看到发牌/买3/进贡横幅后高频轮询（100ms），第一时间捕捉开局瞬间；
                # 使用 cancel_ev.wait 以便点击【停止】时立刻退出。
                if cancel_ev.wait(0.10 if banner_seen else 0.35):
                    result["cancelled"] = True
                    return
            if self._stop or cancel_ev.is_set():
                result["cancelled"] = True
                return
            # 锚点2 达成（新局刚结束买3/进贡）：
            # 1) 立刻只抓 1 帧（~20ms）并下发空基线进入出牌阶段，让流式线程
            #    在 ~0.2s 内立刻盯住 5 池，彻底避免漏掉开局第一/第二手或乱序；
            # 2) 用刚才抓好的那帧在后台异步跑手牌识别，完成后单独回传校准己方手牌；
            # 3) 若门控期间缓存了飞牌帧，同时在后台异步分析买3/买4/进贡修正 6 人总牌数。
            with self._lock:
                frame, (ox, oy) = self.engine.grab_game()
            pools = self.config.data.get("roi", {}).get("played_pools") or {}
            result["baseline"] = {lbl: Counter() for lbl, r in pools.items() if r}
            result["async_hand"] = bool(roi and roi.get("w"))
            if self._stop or cancel_ev.is_set():
                result["cancelled"] = True
                return
            self._q.put(("lock", result, gen))
            if result["async_hand"] and frame is not None and frame.size:
                def _scan_hand_bg(fr=frame, x0=ox, y0=oy, h_roi=roi, g=gen, cev=cancel_ev):
                    try:
                        if self._stop or cev.is_set():
                            return
                        c = self.engine.recognize_hand(fr, x0, y0)
                        if not (self._stop or cev.is_set()):
                            self._q.put(("hand_calibrated", (g, h_roi), c))
                    except Exception as ex:
                        print(f"[锁定] 异步手牌扫描失败: {ex}")
                threading.Thread(target=_scan_hand_bg, daemon=True,
                                 name="hand-calibrate").start()
            if tt_enabled and tt_bg is not None and len(tt_frames) >= 4:
                tt_snapshot = list(tt_frames)
                def _analyze_transfer_bg(bg=tt_bg, frs=tt_snapshot, lay=tt_layout,
                                         ww=tt_work_w, g=gen, cev=cancel_ev):
                    try:
                        if self._stop or cev.is_set():
                            return
                        t0 = time.perf_counter()
                        tr_res = analyze_transfer_frames(bg, frs, layout=lay, work_width=ww)
                        dt_ms = (time.perf_counter() - t0) * 1000
                        print(f"[买3/进贡] 后台分析完成（{len(frs)} 帧，耗时 {dt_ms:.0f}ms，"
                              f"检出 {len(tr_res.events)} 张飞牌）")
                        if not (self._stop or cev.is_set()):
                            self._q.put(("transfer_deltas", g, tr_res))
                    except Exception as ex:
                        print(f"[买3/进贡] 后台分析失败: {ex}")
                threading.Thread(target=_analyze_transfer_bg, daemon=True,
                                 name="transfer-analyze").start()
            return
        except Exception as e:
            result["error"] = str(e)
        # 不直接在后台线程调 root.after（Windows 上会挂死 Tk 主事件循环），
        # 改走 _q 队列，由主线程 _drain 轮询取出后应用。
        if not (self._stop or cancel_ev.is_set()):
            self._q.put(("lock", result, gen))

    def _lock_apply(self, result):
        """主线程：应用校准/基线/规则状态，并把结果非模态显示到控制台状态行。

        不用模态 messagebox：嵌套 Tk 主循环 + topmost 窗口在部分 Windows/Tk 上
        会原生崩溃（退出码 0xCFFFFFFF），改为状态行提示，不抢焦点、不卡 UI。
        等待超时（牌局始终未出现）则不进入出牌阶段，提示用户开始牌局后重新锁定。
        """
        print("[锁定] 主线程收到锁定结果，开始应用…")
        if result["error"]:
            self._finish_lock([f"己方手牌扫描失败：{result['error']}"])
            return
        roi, cards = result["hand_roi"], result["cards"]
        if result["timeout"]:
            self._finish_lock(
                [f"等待 {int(self._lock_wait())}s 未检测到【发牌中】横幅（牌局开始信号），未锁定。"
                 "请开始牌局后重新点击【锁定开局】。"])
            return  # 不进入出牌阶段，保持当前阶段等待用户重新锁定
        notes = []
        if result.get("async_hand"):
            notes.append("己方手牌后台校准中…")
        elif roi and roi.get("w"):
            total = sum(cards.values())
            expected = self._expected_hand_size()
            if total >= expected - 8:  # 识别偶尔漏几张，允许少 8 张内仍校准
                self.state.calibrate_self(dict(cards))
                top = "  ".join(f"{k}×{v}" for k, v in cards.most_common(6))
                notes.append(f"己方手牌扫描：{total} 张（期望 {expected}），已校准（{top} …）")
            else:
                notes.append(
                    f"己方手牌扫描 {total} 张 < 期望 {expected} 张，跳过覆盖（请检查手牌 ROI）")
        else:
            notes.append("未配置己方手牌 ROI，跳过校准")
        # warm 只更新已抓好的识别基线，不读 mss，无需等待截图锁。
        # 锁定期间常规视觉线程已暂停，此处直接应用才不会阻塞 Tk。
        self.engine.warm(result["baseline"])
        self._stream.reset()  # 清空流式捕获/识别状态，从新基线重新开始
        self.state.lock_start()
        if self.rule_engine is not None:
            self.rule_engine.on_round_clear()
            notes.append("规则层已启用：压牌校验 + 自动纠错，违规出牌会回滚并提示。")
        notes.append("已进入出牌阶段，开始轮询 5 个对手的出牌池。")
        self._finish_lock(notes)

    def _apply_async_hand(self, roi, cards):
        """主线程：应用开局异步手牌扫描结果（保留期间已记录的对手出牌日志）。"""
        if not roi or not roi.get("w") or not isinstance(cards, Counter):
            return
        total = sum(cards.values())
        expected = self._expected_hand_size()
        if total >= expected - 8:
            self.state.calibrate_self(dict(cards))
            # 同步更新规则引擎基线快照中的“己”列，避免后续日志重放把己方手牌冲掉
            if self.rule_engine is not None:
                self_lbl = self.state.labels[0]
                if hasattr(self.rule_engine, "_base_played"):
                    self.rule_engine._base_played[self_lbl] = {
                        k: v for k, v in cards.items() if v > 0
                    }
                self.rule_engine._recompute()
            top = "  ".join(f"{k}×{v}" for k, v in cards.most_common(6))
            self._finish_lock([f"己方手牌扫描：{total} 张（期望 {expected}），已校准（{top} …）"])
            if self._last_transfer_deltas is not None:
                self_lbl = self.state.labels[0]
                d_self = int(self._last_transfer_deltas.get(self_lbl, 0))
                if total != expected + d_self:
                    print(f"[买3/进贡] 校验提示：己方实测 {total} 张，飞牌推算 {expected + d_self} 张"
                          f"（差 {total - (expected + d_self):+d}），请核对牌数")
                else:
                    print(f"[买3/进贡] 己方张数校验一致（{total} 张）")
        else:
            self._finish_lock([
                f"己方手牌扫描 {total} 张 < 期望 {expected} 张，跳过覆盖（请检查手牌 ROI）"
            ])

    def _apply_transfer_result(self, tr_res):
        """主线程：应用买3/买4/进贡飞牌追踪推算的 6 人初始总牌数修正。"""
        if tr_res is None:
            return
        self._last_transfer_deltas = dict(tr_res.deltas or {})
        if not tr_res.events:
            print("[买3/进贡] 未检测到飞牌（无买3/进贡或全员手牌数未变）")
            return
        for i, ev in enumerate(tr_res.events, 1):
            card_tag = f" [{ev.card}]" if ev.card else " [?]"
            print(f"[买3/进贡] #{i}: {ev.src} -> {ev.dst}{card_tag} "
                  f"(点数={len(ev.points)} 夹角={ev.angle_deg:.1f}° 误差={ev.seg_err:.1f}px)")
        self_lbl = self.state.labels[0]
        # 己方若已完成手牌视觉校准，以实测张数为准，不二次叠加；对手直接应用净变化
        skip = (self_lbl,) if self.state.self_known else ()
        self.state.apply_total_deltas(tr_res.deltas, skip_labels=skip)
        changes = [f"{k}{v:+d}" for k, v in tr_res.deltas.items() if v != 0]
        if changes:
            print(f"[买3/进贡] 已自动修正初始牌数：{' '.join(changes)}")
        else:
            print("[买3/进贡] 全部为等量互换，6 人初始牌数均为默认张数")
        if self.state.self_known:
            expected = self._expected_hand_size()
            actual = self.state._by_label(self_lbl).initial_total
            d_self = int(tr_res.deltas.get(self_lbl, 0))
            if actual != expected + d_self:
                print(f"[买3/进贡] 校验提示：己方实测 {actual} 张，飞牌推算 {expected + d_self} 张"
                      f"（差 {actual - (expected + d_self):+d}），请核对牌数")
            else:
                print(f"[买3/进贡] 己方张数校验一致（{actual} 张）")

    def _finish_lock(self, notes):
        """锁定流程收尾：控制台打印 + 控制台面板状态行非模态提示。"""
        print("[锁定] " + " / ".join(notes))
        try:
            if self._controls is not None:
                self._controls.show_lock_notes(notes)
        except Exception as e:
            print(f"[锁定] 状态行提示失败: {e}")

    def _expected_hand_size(self) -> int:
        deck = self.config.initial_deck
        return sum(deck.values()) // max(1, len(self.config.player_labels))

    def _lock_wait(self) -> float:
        # 默认 0 表示持续扫描，不超时退出（由【停止】按钮手动终止）
        return float(self.config.data.get("lock_wait_s", 0))

    def _post_banner_wait(self) -> float:
        return float(self.config.data.get("lock_clear_wait_s", 20))

    def reset(self):
        with self._lock:
            self.engine.reset()
        if self.rule_engine is not None:
            self.rule_engine.reset()
        self._stream.reset()


def main():
    setup_logging()  # 全部输出落盘 logs/app_*.log；主线程卡死自动转储堆栈
    config = ConfigManager()
    state = GameStateManager(config)

    # 界面缩放：按 config.ui_scale（0=自动按当前显示器 DPI 动态缩放）
    manual_scale = config.data.get("ui_scale") or 0
    configure(manual_scale, manual=bool(manual_scale))

    root = tk.Tk()
    root.withdraw()  # 主窗口隐藏，只显示合并后的主窗口

    # 授权门禁（入口 1）：默认 NullLicenseProvider 直接放行；
    # 启用远程卡密后在此校验本地加密凭证，未激活则弹出卡密激活窗。
    license_mgr = get_license_manager()
    if not license_mgr.require_license(root):
        root.destroy()
        return

    # Tk 回调异常进日志（默认只打到 stderr，且会中断 after 循环）
    def _tk_exc(exc, val, tb):
        sys.stderr.write("Tk 回调异常:\n" + "".join(
            traceback.format_exception(exc, val, tb)))

    root.report_callback_exception = _tk_exc

    # 未显式指定字号的控件（表头/标签/下拉框等）跟随默认字体，并支持跨屏动态刷新
    def _sync_default_fonts(_s=None):
        try:
            tkfont.nametofont("TkDefaultFont").configure(size=fsize(9))
            tkfont.nametofont("TkTextFont").configure(size=fsize(9))
        except Exception:
            pass

    _sync_default_fonts()
    on_scale_change(_sync_default_fonts)

    # 单一主窗口：统一现代暗色主题 + 纤细自定义深色标题栏（免受高 DPI 系统大标题栏挤压）
    win = tk.Toplevel(root)
    win.title(APP_NAME)
    win.configure(bg=BG_APP)
    # 不默认置顶：置顶会盖住游戏画面，还会污染相位区抓屏（抓到面板而不是
    # 游戏 → 发牌横幅检测失效）。默认停靠到游戏窗口右侧；F7 临时切换置顶。
    win.attributes("-topmost", bool(config.data.get("ui_topmost", False)))

    def _toggle_topmost(_event=None):
        cur = win.attributes("-topmost")
        win.attributes("-topmost", not cur)
        print(f"[UI] 置顶已{'关闭' if cur else '开启'}（F7 切换）")

    win.bind("<F7>", _toggle_topmost)

    # 关闭主窗口时停掉后台视觉线程并退出（否则隐藏 root 会让进程残留）
    def _on_close():
        license_mgr.stop_heartbeat()
        tracker.stop()
        recorder.stop()
        root.destroy()

    win.protocol("WM_DELETE_WINDOW", _on_close)

    win_shell = tk.Frame(win, bg=BG_APP, highlightbackground=BORDER_GOLD, highlightthickness=1)
    win_shell.pack(fill="both", expand=True)

    build_custom_titlebar(
        win,
        win_shell,
        APP_NAME,
        on_close=_on_close,
        minimizable=True,
        show_in_taskbar=True,
    )

    table_frame = tk.Frame(win_shell, bg=BG_PANEL)
    table_frame.pack(fill="both", expand=True, padx=sp(6), pady=(sp(4), sp(6)))

    engine = VisionEngine(config)
    lock = threading.Lock()  # 串行化抓屏 + 基线读写，规则层查 last_pool 也用它
    rule_engine = RoundEngine(state, config, engine=engine, lock=lock)
    tracker = VisionTracker(root, config, state, engine,
                            rule_engine=rule_engine, lock=lock, parent=win,
                            license_mgr=license_mgr)
    recorder = ScreenRecorder(engine, lock)
    sample_collector = PoolSampleCollector(engine, config, lock)

    def _do_start():
        if not license_mgr.guard_check():
            _on_license_invalid(license_mgr.current_info)
            return
        if state.phase == Phase.GAME or tracker.is_scanning:
            return
        tracker.lock_and_calibrate()
        dashboard.set_scanning(True)

    def _do_stop():
        if state.phase == Phase.GAME:
            return
        tracker.stop_scanning()
        dashboard.set_scanning(False)
        dashboard.set_idle_status("已停止 · 等待开始")

    def _do_reset():
        if not license_mgr.guard_check():
            _on_license_invalid(license_mgr.current_info)
            return
        tracker.stop_scanning()
        state.reset()
        tracker.reset()
        tracker.lock_and_calibrate()
        dashboard.set_scanning(True)

    _sampling = [False]

    def _do_capture_sample():
        if _sampling[0]:
            return
        _sampling[0] = True
        print("[训练素材] 正在采集当前出牌池…")

        def _work():
            try:
                res = sample_collector.capture()
                print(f"[训练素材] 已保存 {res.get('count', 0)} 个出牌池 PNG -> {res.get('dir', '')}")
            except Exception as e:
                print(f"[训练素材] 采集失败: {e}")
            finally:
                _sampling[0] = False

        threading.Thread(target=_work, daemon=True).start()

    def _do_toggle_record():
        path = recorder.toggle()
        if path:
            print(f"[录屏] 已保存：{path}（可用 python scripts/replay.py 回测）")
        else:
            print("[录屏] 已开始录屏（F9 停止）")

    def _sync_license_badge(info=None):
        if not license_mgr.is_enabled:
            return
        cur = info or license_mgr.current_info
        dashboard.set_license_status(cur.summary_text, warning=cur.is_expiring_soon)

    def _do_open_license():
        if license_mgr.open_license_dialog(root):
            _sync_license_badge()

    dashboard = DashboardUI(
        root,
        config,
        parent=table_frame,
        on_start=_do_start,
        on_stop=_do_stop,
        on_reset=_do_reset,
        on_adjust_total=state.adjust_total,
        on_license_click=_do_open_license if license_mgr.is_enabled else None,
    )
    _sync_license_badge()
    tracker._controls = dashboard  # 锁定结果/遮挡提示目标（非模态）
    state.on_change(lambda players, pool: dashboard.refresh(
        players, pool, state.self_known, state.phase))

    # 快捷键：F5 重置 / F6 开始锁定；F8 采样与 F9 录屏在正式打包版中默认关闭（可用配置开启）
    win.bind("<F5>", lambda _e: _do_reset())
    win.bind("<F6>", lambda _e: _do_start())
    if config.data.get("enable_dev_hotkeys", not IS_FROZEN):
        win.bind("<F8>", lambda _e: _do_capture_sample())
        win.bind("<F9>", lambda _e: _do_toggle_record())

    # 后台定时心跳（入口 2）：仅在启用远程卡密模式时生效，掉线/被顶号时安全停机并提示重新激活
    _handling_invalid = [False]

    def _on_license_invalid(info):
        def _handle():
            if _handling_invalid[0]:
                return
            _handling_invalid[0] = True
            try:
                tracker.stop_scanning()
                dashboard.set_scanning(False)
                dashboard.set_idle_status(f"授权失效：{info.message}")
                # 隐藏主窗口，阻止在未重新激活状态下继续交互
                try:
                    win.withdraw()
                except Exception:
                    pass
                if not license_mgr.require_license(root):
                    _on_close()
                    return
                try:
                    win.deiconify()
                except Exception:
                    pass
                _sync_license_badge()
                # 重新激活成功后重启心跳线程（原心跳线程已在失效时退出）
                license_mgr.start_heartbeat(on_invalid=_on_license_invalid, on_refresh=_on_license_refresh)
            finally:
                _handling_invalid[0] = False
        try:
            root.after(0, _handle)
        except Exception:
            pass

    def _on_license_refresh(info):
        try:
            root.after(0, lambda: _sync_license_badge(info))
        except Exception:
            pass

    license_mgr.start_heartbeat(on_invalid=_on_license_invalid, on_refresh=_on_license_refresh)

    # 窗口大小锁死（默认开启，配合 config.ui_scale=1.0 彻底避免跨屏拖动时缩放跳变）
    ui_lock_size = bool(config.data.get("ui_lock_size", True))
    _locked_current = [None]     # 当前锁定的 (w, h)
    _guard_job = [None]

    def _apply_locked_size(w: int, h: int):
        w, h = max(1, int(w)), max(1, int(h))
        _locked_current[0] = (w, h)
        win.minsize(w, h)
        win.maxsize(w, h)
        win.resizable(False, False)
        win.geometry(f"{w}x{h}")

    state._notify()

    # 小屏高度防溢出（如 1366x768 / 1280x720 笔记本）：若窗口自然高度超出目标显示器
    # 工作区 94%，按比例自动收缩一次缩放系数，确保底部按钮不被任务栏裁切。
    try:
        win.update_idletasks()
        _hwnd_ref = engine.find_game_window()
        _mx, _my, _mw, _mh = get_monitor_work_rect(_hwnd_ref)
        _req_h = win.winfo_reqheight()
        if _mh > 200 and _req_h > int(_mh * 0.94):
            _fit = max(0.60, ui_scale() * (_mh * 0.92 / float(_req_h)))
            if apply_scale(_fit, force=True):
                win.update_idletasks()
                print(f"[UI] 屏幕工作区高度 {_mh}px，自动微调缩放至 {_fit:.2f}x 防止溢出")
    except Exception:
        pass

    if ui_lock_size:
        win.update_idletasks()
        cfg_size = config.data.get("ui_size")
        if (isinstance(cfg_size, (list, tuple)) and len(cfg_size) == 2
                and cfg_size[0] > 0 and cfg_size[1] > 0):
            init_size = (int(cfg_size[0]), int(cfg_size[1]))
        else:
            init_size = (win.winfo_reqwidth(), win.winfo_reqheight())
        _apply_locked_size(*init_size)

        # 跨屏拖动守卫：Windows Per-Monitor DPI 下系统若强行改写窗口尺寸，立刻拉回锁定宽高（不动位置）
        def _enforce_locked_size():
            _guard_job[0] = None
            target = _locked_current[0]
            if not target:
                return
            try:
                if (win.winfo_width(), win.winfo_height()) != target:
                    win.geometry(f"{target[0]}x{target[1]}")
            except Exception:
                pass

        def _on_locked_configure(event):
            if event.widget is not win:
                return
            target = _locked_current[0]
            if target and (event.width, event.height) != target:
                if _guard_job[0] is not None:
                    try:
                        win.after_cancel(_guard_job[0])
                    except Exception:
                        pass
                _guard_job[0] = win.after_idle(_enforce_locked_size)

        win.bind("<Configure>", _on_locked_configure)
    elif not is_manual_scale():
        # 跨屏动态 DPI 自适应：仅在未锁死尺寸且 ui_scale=0 时启用
        _dpi_job = [None]

        def _check_window_dpi():
            _dpi_job[0] = None
            try:
                import ctypes as _ct
                u = _ct.windll.user32
                u.GetParent.argtypes = [_ct.c_void_p]
                u.GetParent.restype = _ct.c_void_p
                wid = win.winfo_id()
                hwnd_top = u.GetParent(wid) or wid
                new_s = get_window_scale(hwnd_top)
                if apply_scale(new_s):
                    win.update_idletasks()
                    x, y = win.winfo_x(), win.winfo_y()
                    w, h = win.winfo_reqwidth(), win.winfo_reqheight()
                    win.geometry(f"{w}x{h}+{x}+{y}")
                    print(f"[UI] 检测到显示器缩放变化 → {int(round(new_s * 100))}%，已自适应")
            except Exception:
                pass

        def _on_configure(_event=None):
            if _dpi_job[0] is not None:
                try:
                    win.after_cancel(_dpi_job[0])
                except Exception:
                    pass
            _dpi_job[0] = win.after(150, _check_window_dpi)

        win.bind("<Configure>", _on_configure)

    # 停靠到游戏窗口右侧（按游戏所在显示器的工作区定位，支持外接屏与副屏负坐标）。
    if config.data.get("ui_dock_right", True):
        try:
            hwnd = engine.find_game_window()
            if hwnd:
                if not ui_lock_size:
                    # 未锁死尺寸时按游戏所在显示器的真实 DPI 调整缩放
                    apply_scale(get_window_scale(hwnd))
                    win.update_idletasks()
                gx, gy, gw, gh = engine.window_screen_rect(hwnd)
                mx, my, mw, mh = get_monitor_work_rect(hwnd)
                ww, wh = _locked_current[0] or (win.winfo_reqwidth(), win.winfo_reqheight())
                x = min(gx + gw + 8, max(mx, mx + mw - ww))
                y = min(max(my, gy), max(my, my + mh - wh))
                win.geometry(f"{ww}x{wh}+{x}+{y}" if ui_lock_size else f"+{x}+{y}")
                print(f"[UI] 已停靠到游戏窗口右侧 ({x},{y})，F7 可临时置顶")
        except Exception as e:
            print(f"[UI] 停靠定位失败: {e}")

    tracker.start()
    root.mainloop()


if __name__ == "__main__":
    main()
