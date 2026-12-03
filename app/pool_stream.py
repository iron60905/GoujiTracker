"""流式池子识别：抓取与识别解耦 + 快速/精准两档模型级联。

设计目标（v1，按假设落地，实盘验证后再调参）：
  1. 抓取线程按固定节奏（默认 70ms）一次抓取覆盖 5 池+阶段横幅区的包围盒，
     识别线程从队列异步消化 —— 识别不再阻塞抓图节奏，快速连续出牌不丢帧。
  2. 每池"最新帧优先"：新帧到达时该池未处理的旧帧作废（动画中间态自动折叠）。
  3. 触发词是"池子内容 vs 上次已确认值发生变化"（缩略图对比，~1ms/池），
     清空/回收同样触发，不会漏掉"上一手被盖掉"的重置事件。
  4. 识别内部两档级联（PoolYoloRecognizer.cascade）：fast(320) 一线 +
     balanced(416) 兜底；无需第二个"有没有牌"的探测模型。
  5. 提交侧稳定门：capture 侧验证"画面连续稳定 stable_hits 帧"的落定帧才喂
     给 diff_pools，且连续两次落定读数一致才提交（第二次走同图缓存，只慢
     ~70ms；识别抖动单帧误读不提交）。清空需连续 3 次落定空读（防瞬时误空
     重置基线）。animation 帧只喂一份、够不到稳定门。推送策略：从已确认
     状态进入变化立即推理（抓短命状态）；动画持续中不推（中间态无提交价值，
     省 CPU）；落定后连续两次复读完成提交；两级优先级队列保证落定读数不被
     动画读数积压。
  6. suspicious（有字形/红色但两级模型读空）不阻断提交，仅作观测日志：池子
     ROI 里常驻 UI 文字会让空池 glyph_blobs 非空，若拦截会导致清空事件永远
     无法提交（基线不重置）。两级模型一致读空即信任（训练集含空池负样本）。
  7. 牌局进行中【不做阶段识别】（2026-08-08 实盘决定）：深色横幅检测在局中
     频繁误触发，清空日志/重置基线反而造成干扰。轮次切换由【锁定开局 F6】
     流程管理（横幅等待/手牌校准/基线预热/日志清空都在那里）。

锁序约定：main_lock（抓屏/规则状态）→ _cond（流内部状态），cond 块内绝不
再取 main_lock，避免与识别线程形成环。
"""
import threading
import time
from collections import deque

import numpy as np

try:
    from .pool_yolo import STATUS_SUSPICIOUS
except Exception:  # onnxruntime 缺失等场景
    STATUS_SUSPICIOUS = "suspicious"

_SUIT_SYMBOLS = ("♠", "♥", "♣", "♦")


def _format_sig(sig):
    return " ".join(f"{s}{k}" for s, k in sig) if sig else ""


def _sig_has_exact_suits(sig):
    """签名非空、包含至少一张普通牌花色，且不含不确定标记 '?'。"""
    if not sig:
        return False
    has_suit = any(s in _SUIT_SYMBOLS for s, _ in sig)
    has_unknown = any(s == "?" for s, _ in sig)
    return has_suit and not has_unknown


def _suits_compatible(prev_sig, cur_sig):
    """判定两手牌的点数与花色序列是否一致（允许单张遮挡 '?' 容错，但绝不混淆不同花色）。

    返回 (matched: bool, has_confirmed_suit: bool)。
    """
    if not prev_sig or not cur_sig or len(prev_sig) != len(cur_sig):
        return False, False
    confirmed = 0
    total_suited = 0
    for (ps, pk), (cs, ck) in zip(prev_sig, cur_sig):
        if pk != ck:
            return False, False
        if ps in _SUIT_SYMBOLS or cs in _SUIT_SYMBOLS or ps == "?" or cs == "?":
            total_suited += 1
            if ps in _SUIT_SYMBOLS and cs in _SUIT_SYMBOLS:
                if ps != cs:
                    return False, False
                confirmed += 1
    if total_suited > 0:
        # 至少有一半普通牌花色明确一致，且所有明确花色无任何冲突
        return confirmed >= max(1, (total_suited + 1) // 2), True
    return True, False


def _is_same_hand_after_clear(prev_sig, cur_sig, cleared_dt,
                              suit_window_s=15.0, nosuit_window_s=2.5):
    """判定清空后重新出现的牌是否为同一手牌（假清空回弹）。

    - 只要任意一张明确花色不同（例如 ♣K×3 → ♥K×3），立刻返回 False（不去重）；
    - 点数与花色序列一致（允许边缘遮挡 '?' 容错）且在防抖窗口内 → 返回 True（去重）；
    - 纯王/鹰等无花色牌仅在极短窗口（默认 2.5s）内去重。
    """
    if not prev_sig or not cur_sig or cleared_dt is None or cleared_dt < 0:
        return False
    matched, has_suit = _suits_compatible(prev_sig, cur_sig)
    if not matched:
        return False
    return cleared_dt <= (suit_window_s if has_suit else nosuit_window_s)


class PoolStreamTracker:
    def __init__(self, config, engine, main_lock, on_event,
                 is_locking=None, is_game=None):
        self.config = config
        self.engine = engine
        self._main_lock = main_lock
        self._on_event = on_event          # (kind, label, cards) -> 入队给主线程
        self._is_locking = is_locking or (lambda: False)
        self._is_game = is_game or (lambda: True)
        s = config.data.get("pool_stream") or {}
        self.enabled = bool(s.get("enabled", True))
        self.interval = max(0.03, float(s.get("interval_ms", 70)) / 1000.0)
        self.fallback_interval = max(
            self.interval, float(s.get("fallback_interval_ms", 150)) / 1000.0)
        self.stable_hits = max(2, int(s.get("stable_hits", 2)))
        self.retry_s = max(0.2, float(s.get("unconfirmed_retry_s", 1.0)))
        self.suit_dedup_window_s = float(s.get("suit_dedup_window_s", 15.0))
        self.nosuit_dedup_window_s = float(s.get("nosuit_dedup_window_s", 2.5))
        self.debug = bool(s.get("debug", False)
                          or config.data.get("pool_debug", False))
        self._stop = threading.Event()
        self._cond = threading.Condition()
        # 两级队列：hi = 落定帧读数（stable >= stable_hits，提交用，优先），
        # lo = 变化首帧读数（动画/新状态初探）。短暂空窗/快速接牌时，hi 优先
        # 保证提交读数不被动画读数积压过期。
        self._queue_hi = deque()
        self._queue_lo = deque()
        self._pending = {}                  # label -> entry{seq,img,thumb,stable}（最新帧）
        self._state = {}                    # label -> 捕获/提交状态（见 _ingest）
        self._threads = []
        # 遮挡检测状态（游戏窗口被其他窗口盖住时暂停识别，防错牌）
        self._occluded = False              # 当前是否被遮挡
        self._recovering = False            # 遮挡已消失，等待主线程预热基线完成
        self._occluded_names = []
        self._last_occ_check = 0.0
        self._occ_check_interval = max(0.2, float(s.get("occlusion_check_interval_s", 0.5)))
        self._occ_cover_ratio = float(s.get("occlusion_cover_ratio", 0.15))

    # ---------- 生命周期 ----------
    def start(self):
        if not self.enabled:
            return
        iv = int(self.interval * 1000)
        desc = "模板匹配"
        yolo = getattr(self.engine, "_pool_yolo", None)
        if yolo is not None:
            desc = yolo.describe()
        print(f"[视觉] 流式池子调度：抓取 {iv}ms/帧 与识别解耦，"
              f"每池最新帧优先；识别={desc}；两次落定一致提交（清空需 3 次）；"
              f"可疑态 {self.retry_s:.1f}s 限流重试")
        t1 = threading.Thread(target=self._capture_loop, daemon=True,
                              name="pool-capture")
        t2 = threading.Thread(target=self._recognize_loop, daemon=True,
                              name="pool-recognize")
        self._threads = [t1, t2]
        t1.start()
        t2.start()

    def stop(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        for t in self._threads:
            t.join(timeout=2.0)

    def reset(self):
        """清空流状态（锁定应用/手动重置后调用）。"""
        with self._cond:
            self._queue_hi.clear()
            self._queue_lo.clear()
            self._pending.clear()
            self._state.clear()

    def set_occluded(self, occluded, names=None):
        """外部强制设置遮挡状态（预留；正常由抓取线程自动检测）。"""
        self._occluded = occluded
        self._occluded_names = list(names or [])
        if not occluded:
            self._recovering = False

    def finish_recover(self):
        """遮挡恢复后的基线预热已完成，允许抓取线程恢复抓取。"""
        self._recovering = False

    def _check_occlusion(self):
        """节流检测游戏窗口是否被遮挡；状态变化时通知主线程。"""
        now = time.monotonic()
        if now - self._last_occ_check < self._occ_check_interval:
            return
        self._last_occ_check = now
        try:
            occ, names = self.engine.window_occluded(
                cover_ratio=self._occ_cover_ratio)
        except Exception:
            return
        if occ != self._occluded:
            self._occluded = occ
            self._occluded_names = list(names)
            if occ:
                self._recovering = False   # 又遮挡了，取消待恢复状态
                self._on_event("occluded", None, list(names))
                print(f"[视觉] 游戏窗口被遮挡（{', '.join(names[:3])}），暂停识别")
            else:
                # 遮挡消失：进入 recovering，保持暂停抓取，等主线程完成
                # 基线预热（把当前画面设为基线，避免遮挡期间的差异被当成
                # 新出牌）。主线程预热完调用 finish_recover() 才恢复。
                self._recovering = True
                self._on_event("occluded_clear", None, None)
                print("[视觉] 遮挡消失，等待基线预热后恢复识别")

    # ---------- 抓取线程 ----------
    def _capture_loop(self):
        last_err_print = 0.0
        last_hb = 0.0
        while not self._stop.is_set():
            t0 = time.perf_counter()
            windowed = True
            try:
                if self._is_locking():
                    time.sleep(self.interval)
                    continue
                # 遮挡检测：被遮挡时不抓不识别（抓回来是遮挡物像素）
                self._check_occlusion()
                if self._occluded or self._recovering:
                    time.sleep(self.fallback_interval)
                    continue
                # 窗口枚举放锁外（2026-08-17 卡死根因：枚举在锁内被挂起窗口
                # 阻塞 → 主线程等锁 UI 无响应）。矩形缓存 2s TTL。
                self.engine.refresh_window_cache()
                with self._main_lock:
                    frame, ox, oy, windowed = self.engine.grab_union_frame()
                    if frame is None or frame.size == 0:
                        # 窗口缺失：等待重试，不回退全屏（避免抓取尺寸切换
                        # 触发 mss DIB 重建崩溃）
                        windowed = False
                    elif self._is_game():
                        # 牌局中不做阶段识别（2026-08-08 实盘决定：深色横幅
                        # 检测在局中频繁误触发，清日志/重置基线反而干扰）
                        self._ingest_regions(frame, ox, oy)
            except Exception as e:
                now = time.perf_counter()
                if now - last_err_print > 5.0:
                    last_err_print = now
                    print(f"[流式] 抓取异常: {e}")
            now = time.perf_counter()
            if now - last_hb > 30.0:
                last_hb = now
                with self._cond:
                    print(f"[流式] 心跳: 队列 hi={len(self._queue_hi)} "
                          f"lo={len(self._queue_lo)} 待处理={len(self._pending)}")
            elapsed = time.perf_counter() - t0
            wait = (self.fallback_interval if not windowed else self.interval) - elapsed
            if wait > 0:
                self._stop.wait(wait)

    def _ingest_regions(self, frame, ox, oy):
        pools = self.config.data.get("roi", {}).get("played_pools") or {}
        # 联合帧是按窗口坐标缩放后的包围盒抓的（grab_union_frame 用
        # _scale_roi_for_size 算 x0/y0），所以这里每个 ROI 也要先缩放到
        # 窗口坐标再裁，否则参考尺寸 1976x1244 与实际窗口 1998x1267 的
        # ~1-2% 差异会让牌池整体偏移 3-12px（牌角错位 → 识别出错）。
        rect = self.engine._win_cache.get("rect") if hasattr(
            self.engine, "_win_cache") else None
        ww = rect[2] if rect else 0
        hh = rect[3] if rect else 0
        vp = (self.engine.get_viewport_for_size(ww, hh)
              if (ww > 0 and hh > 0 and hasattr(self.engine, "get_viewport_for_size"))
              else None)
        for label, roi in pools.items():
            if not roi:
                continue
            r = roi
            if ww > 0 and hh > 0:
                r = self.engine._scale_roi_for_size(roi, ww, hh, key=label, vp=vp)
            img = self.engine.crop_roi(frame, ox, oy, r, scaled=True, key=label)
            if img is None or img.size == 0:
                continue
            self._ingest(label, img)

    def _ingest(self, label, img):
        """缩略图变化门 + 最新帧入队。

        推入条件（提交侧 diff_pools 需要 2 次相同读数，这里为它供料）：
          - 从"已确认"状态进入变化 → 立刻推（抓短命状态，别等稳定）
          - 动画持续中（未确认且每帧都变）→ 不推，中间态无提交价值，省推理
          - 画面连续稳定 stable_hits 帧且未确认 → 推（落定第一次读数）
          - 再稳定一帧 → 再推一次（落定第二次读数 → 提交）
          - 仍未确认（可疑态/模型分歧）→ 按 unconfirmed_retry_s 限流重试
        """
        thumb = self.engine._region_thumb(img)
        if thumb is None:
            return
        now = time.monotonic()
        tol = self.engine._pool_cache_tol
        with self._cond:
            st = self._state.get(label)
            if st is None:
                st = {"last_thumb": None, "stable": 0, "push_seq": 0,
                      "last_proc_seq": 0, "confirmed": False, "last_enq_ts": 0.0,
                      "result": None, "result_thumb": None}
                self._state[label] = st
            if st["last_thumb"] is None or not self.engine._thumb_same(
                    thumb, st["last_thumb"], tol=tol):
                changed = True
                was_confirmed = st["confirmed"]
                st["stable"] = 1
                st["confirmed"] = False
            else:
                changed = False
                st["stable"] += 1
            st["last_thumb"] = thumb
            push = False
            if changed:
                push = was_confirmed
            elif not st["confirmed"]:
                if st["stable"] in (self.stable_hits, self.stable_hits + 1):
                    push = True
                elif (st["stable"] > self.stable_hits + 1
                        and now - st["last_enq_ts"] >= self.retry_s):
                    push = True
            if push:
                st["push_seq"] += 1
                st["last_enq_ts"] = now
                entry = {"seq": st["push_seq"], "img": img, "thumb": thumb,
                         "stable": st["stable"], "label": label,
                         "push_ts": time.monotonic()}
                self._pending[label] = entry
                target = (self._queue_hi if st["stable"] >= self.stable_hits
                          else self._queue_lo)
                target.append(entry)   # 队列存条目引用：弹出时按 seq 判定新旧
                if self.debug:
                    tier = "hi" if st["stable"] >= self.stable_hits else "lo"
                    print(f"[流式] push {label} seq={st['push_seq']} "
                          f"stable={st['stable']} tier={tier}")
                self._cond.notify_all()

    # ---------- 识别线程 ----------
    def _recognize_loop(self):
        while not self._stop.is_set():
            with self._cond:
                if not self._queue_hi and not self._queue_lo:
                    self._cond.wait(timeout=0.5)
                    continue
                q = self._queue_hi if self._queue_hi else self._queue_lo
                entry = q.popleft()
                label = entry["label"]
                st = self._state.get(label)
                if st is None:
                    continue
                if entry["seq"] <= st.get("last_proc_seq", 0):
                    continue                       # 已处理过的重复条目
                pending = self._pending.get(label)
                superseded = pending is not None and pending["seq"] != entry["seq"]
                if superseded and entry.get("stable", 0) < self.stable_hits:
                    continue                       # 动画帧被更新帧取代 → 丢弃
                # 落定帧（capture 已验证稳定 >= stable_hits）即使被更新帧取代也
                # 按序处理：每池状态时序完整，快速接牌时上一手不会蒸发。
                st["last_proc_seq"] = entry["seq"]
                img = entry["img"]
                thumb = entry["thumb"]
                cached = (thumb is not None and st.get("result_thumb") is not None
                          and np.array_equal(thumb, st["result_thumb"]))
                if cached:
                    cnt, status, sig = st["result"]
            t0 = time.perf_counter()
            if not cached:
                try:
                    yolo = getattr(self.engine, "_pool_yolo", None)
                    sig = ()
                    if yolo is not None:
                        if hasattr(yolo, "recognize_with_suits"):
                            cnt, status, sig = yolo.recognize_with_suits(img, label=label)
                        elif hasattr(yolo, "_ref_pool_h"):
                            cnt, status = yolo.recognize_status(img, label=label)
                        else:
                            cnt, status = yolo.recognize_status(img)
                    else:
                        cnt = self.engine.recognize_pool_img(img)
                        status = "ok"
                except Exception as e:
                    print(f"[流式] {label} 识别异常: {e}")
                    with self._cond:
                        st["confirmed"] = False
                    continue
                with self._cond:
                    st["result"] = (cnt, status, sig)
                    st["result_thumb"] = thumb
            dt = (time.perf_counter() - t0) * 1000.0
            wait_ms = (time.monotonic() - entry.get("push_ts", 0.0)) * 1000.0
            self._commit(label, entry, st, cnt, status, sig)
            if self.debug:
                tag = "cache" if cached else f"{dt:.0f}ms"
                sig_txt = f" [{_format_sig(sig)}]" if sig else ""
                print(f"[流式] {label} {tag} stable={entry.get('stable', 0)} "
                      f"排队{wait_ms:.0f}ms status={status} {dict(cnt)}{sig_txt}")

    def _commit(self, label, entry, st, cnt, status, sig=()):
        """带帧号提交：过期结果丢弃；其余统一走 diff_pools 稳定门。

        提交规则（2026-08-17 实盘修正，防重复记录）：
          - 落定帧每次只喂一份 diff_pools，连续两次落定读数一致才提交
            （第二次来自 stable+1 的缓存复读，只慢 ~70ms）。识别抖动
            （9×3↔9×4）单帧误读不再提交。
          - 清空（空读数）需连续 3 次落定空读才确认：第 1 次只更新 last_pool
            不喂 diff_pools（防"池子还亮着牌但瞬时误读空"重置基线 → 同一手牌
            被再次提交成新手牌），第 2、3 次连喂触发清空。真实清空持续到
            下一手出牌，~400ms 的确认延迟无影响。
          - 动画帧（stable==1）只喂一份，够不到稳定门，不会误提交。

        suspicious（有字形/红色但两级模型读空）不阻断提交：池子 ROI 里常驻
        UI 文字（张数标签等）会让空池 glyph_blobs 非空，若拦截会导致清空事件
        永远无法提交（基线不重置）。两级模型一致读空即信任，debug 留观测。
        """
        with self._main_lock:
            settled = entry.get("stable", 0) >= self.stable_hits
            if not settled:
                with self._cond:
                    if entry["seq"] != st.get("push_seq"):
                        return                  # 动画帧已被更新帧取代，结果过期
                self.engine.last_pool[label] = cnt
                self.engine.diff_pools({label: cnt})
                return
            with self._cond:
                if not cnt:
                    st["empty_hits"] = st.get("empty_hits", 0) + 1
                else:
                    st["empty_hits"] = 0
                empty_hits = st.get("empty_hits", 0)
            self.engine.last_pool[label] = cnt   # last_pool 始终最新（规则层兜底用）
            if not cnt and empty_hits < 2:
                # 第一次落定空读只更新 last_pool、不喂 diff_pools（防瞬时
                # 误空重置基线）；第 2、3 次落定空读连喂 → 第 3 次确认清空
                return
            new_evt = None
            cleared_evt = False
            dedup_msg = None
            commit_sig_msg = None
            self.engine.last_pool[label] = cnt
            new, cleared, _ = self.engine.diff_pools({label: cnt})
            if new.get(label):
                new_evt = dict(new[label])
            if cleared:
                cleared_evt = True
            now_mono = time.monotonic()
            with self._cond:
                hits = self.engine._stable_hits.get(label, 0)
                if new_evt or cleared_evt or hits >= self.engine.stable_polls:
                    st["confirmed"] = True
                if cleared_evt:
                    st["last_cleared_ts"] = now_mono
                elif new_evt:
                    prev_sig = st.get("last_committed_sig")
                    cleared_ts = st.get("last_cleared_ts")
                    cleared_dt = (now_mono - cleared_ts) if cleared_ts is not None else None
                    if _is_same_hand_after_clear(
                            prev_sig, sig, cleared_dt,
                            suit_window_s=self.suit_dedup_window_s,
                            nosuit_window_s=self.nosuit_dedup_window_s):
                        dedup_msg = (
                            f"[流式] 花色去重：{label} 假清空后原牌重现 {new_evt} "
                            f"[{_format_sig(sig)}]（清空后 {cleared_dt:.1f}s），跳过重复记账"
                        )
                        new_evt = None
                    else:
                        st["last_committed_sig"] = sig
                        st["last_cleared_ts"] = None
                        if sig:
                            commit_sig_msg = f"[流式] {label} 提交 [{_format_sig(sig)}]"
            if dedup_msg:
                print(dedup_msg)
            if commit_sig_msg:
                print(commit_sig_msg)
            if new_evt:
                self._on_event("play", label, new_evt)
            if cleared_evt:
                self._on_event("pool_clear", label, None)
            if self.debug and status == STATUS_SUSPICIOUS:
                print(f"[流式] {label} 两级模型读空（suspicious），"
                      f"已按空提交/稳定计数")
