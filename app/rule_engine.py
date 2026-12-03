"""规则层：回合建模 + 出牌日志（日志即真值）。

RoundEngine 维护出牌日志（app.play_log.PlayLog）与桌面压牌链：
  - 视觉/手动出牌统一走 play()；
  - auto_correct=false（默认）：压牌违规 → 标红挂起（不计数、不进链），
    由人工在日志面板裁决：确认 / 修改 / 删除 / 插入；
  - auto_correct=true（旧行为，保留开关）：违规直接回滚（不改日志）；
  - 计数结果 = 锁定基线（state.snapshot_played）+ 日志中已生效记录重放，
    每次裁决后统一重算（state.restore_played）。

压牌判定使用 app.gouji_rules（主播确认规则 2026-08-08）：
同张数逐位比点 + 杀花牌（拆开逐个杀，张数可膨胀）+ 挂 2 万能（只能代表
2~3 普通牌点，不能杀花）+ 主牌点 2 只能被真实王/鹰压。

牌桌规则（主播 2026-08-03 确认）：
  - 每人池子只显示最新一手（原位更新），压牌链推进时最老一手被回收
  - 单池清空 = 被回收，不是新一轮；只有全场清空才是新一轮
  - 同一人连续出牌 = 赢后重发，不校验压牌
"""
from collections import Counter

from .config import CARD_KEYS
from .gouji_rules import check as rules_check
from .play_log import STATUS_FLAGGED, STATUS_OK, PlayLog


def beats(play, top, row_order=None):
    """play 能否压住 top（兼容旧调用；默认按 CARD_KEYS 牌点序）。"""
    return rules_check(play, top, row_order or list(CARD_KEYS))[0]


class RoundEngine:
    """回合建模 + 出牌日志。所有出牌（视觉/手动）统一入口 play()。"""

    def __init__(self, state, config, engine=None, lock=None):
        self.state = state
        self.config = config
        self.engine = engine    # VisionEngine（违规时查 last_pool 判新一轮/清桌兜底）
        self.lock = lock        # 引擎抓屏/读数的线程锁（读 last_pool 时短暂加锁）
        rg = config.data.get("rule_engine", {}) or {}
        self.enabled = rg.get("enabled", True)
        self.auto_correct = rg.get("auto_correct", False)
        self.on_table = None    # (player, {牌型: 张数}) 桌面顶牌 = 要压的目标
        self.round_no = 1
        self.hand_no = 0        # 本轮已生效的手数
        self.last_event = ""    # 最近一次事件文本（UI 状态行）
        self._callbacks = []
        self.log = PlayLog(config.row_order)
        self._base_played = {label: Counter()
                             for label in config.player_labels}
        self._snapshot_base()

    # ---------- 观察者 ----------
    def on_change(self, callback):
        self._callbacks.append(callback)

    def _notify(self):
        for cb in self._callbacks:
            cb(self)

    # ---------- 基线/重算 ----------
    def _snapshot_base(self):
        """把 state 当前已出牌固化为日志重算基线（己方校准手牌包含在内）。"""
        self._base_played = self.state.snapshot_played()

    def _recompute(self):
        """日志重放 → 覆盖 state 已出牌 → 刷新压牌链与手数。"""
        totals = {label: Counter(base)
                  for label, base in self._base_played.items()}
        self_label = self.state.labels[0]
        self_known = self.state.self_known
        for rec in self.log.records:
            if rec["kind"] != "play" or rec["status"] != STATUS_OK:
                continue
            if rec["player"] == self_label and self_known:
                continue   # 己方整手已在基线中，后续出牌不重复累计
            totals[rec["player"]] += Counter(rec["cards"])
        self.state.restore_played(totals)
        self.on_table, self._chain_notes = self.log.replay_chain()
        self.hand_no = sum(1 for r in self.log.records
                           if r["kind"] == "play" and r["status"] == STATUS_OK)
        self._notify()

    def reset(self):
        self.log.clear()
        self._snapshot_base()
        self.on_table = None
        self.round_no = 1
        self.hand_no = 0
        self.last_event = ""
        self._recompute()
        self._notify()

    def on_round_clear(self):
        """新一轮发牌：清空本轮流水，基线重新快照（保留跨轮累计口径）。"""
        self.log.clear()
        self._snapshot_base()
        self.on_table = None
        self.round_no += 1
        self.hand_no = 0
        self.last_event = f"第 {self.round_no} 轮开始"
        self._notify()

    # ---------- 压牌判定 ----------
    def _judge(self, player, cards, top):
        """按压牌链判定一手牌。返回 (status, note)。"""
        if top is None:
            return STATUS_OK, "领头"
        if top[0] == player:
            return STATUS_OK, "重发"
        ok, why = rules_check(cards, top[1], self.config.row_order)
        if ok:
            return STATUS_OK, f"压 {top[0]}（{why}）"
        return STATUS_FLAGGED, f"压不住 {top[0]} {top[1]}（{why}）"

    # ---------- 出牌入口 ----------
    def play(self, player, cards, source="vision"):
        """统一出牌入口，返回事件文本（空串 = 无事发生）。"""
        cards = {k: v for k, v in cards.items() if v > 0}
        if not cards:
            return ""
        # 旧行为（auto_correct=true）：完全走旧路径，不碰日志
        if self.auto_correct:
            if source == "manual":
                self.state.play(player, cards)
                self.on_table = (player, cards)
                self.hand_no += 1
                self.last_event = f"{player} 手动打出 {cards}"
                self._notify()
                return self.last_event
            return self._legacy_play(player, cards)
        # 规则层关闭：不校验，直接入日志生效
        if not self.enabled:
            self.log.append_play(player, cards, source, STATUS_OK, "规则层关闭")
            self._recompute()
            self.last_event = f"{player} 打出 {cards}（未校验）"
            self._notify()
            return self.last_event
        # 手动输入 = 权威（主播自己录入），直接生效
        if source == "manual":
            self.log.append_play(player, cards, source, STATUS_OK, "手动录入")
            self._recompute()
            self.last_event = f"{player} 手动打出 {cards}"
            self._notify()
            return self.last_event
        # 视觉路径（日志即真值）
        top = self.on_table
        if top is not None and top[0] != player and self._top_pool_cleared(top):
            # 顶牌池已空（清空事件被漏掉）→ 新领头，并补一条回收记录保持链一致
            self.log.append_clear(top[0])
            top = None
        status, note = self._judge(player, cards, top)
        if (status == STATUS_FLAGGED
                and (self.config.data.get("rule_engine", {}) or {}).get(
                    "auto_reprobe", True)):
            # 标红自动复核：重抓该池 + 640 精确模型复读，修正成功则自动改；
            # 复读为空判定幻影跳过；仍压不住则带复核结果标红等人工
            result = self._auto_reprobe(player, cards, top, note)
            if result is None:
                self.last_event = (f"[复核] {player} 原读 {cards} 判定为幻影"
                                   f"（复读为空），未记录")
                self._notify()
                return self.last_event
            status, cards, note = result
        self.log.append_play(player, cards, source, status, note)
        self._recompute()
        if status == STATUS_OK:
            self.last_event = f"{player} {note} {cards}（第{self.hand_no}手）"
        else:
            self.last_event = (f"[标红] {player} 出 {cards} {note} → 挂起，"
                               f"请在出牌日志面板裁决")
        self._notify()
        return self.last_event

    # ---------- 旧行为：自动回滚（auto_correct=true） ----------
    def _legacy_play(self, player, cards):
        top = self.on_table
        if top is None:
            return self._accept(player, cards, "领头")
        if top[0] == player:
            # 同一人连续 = 赢后重发，不校验压牌（主播 1×K 再 1×K 情形）
            return self._accept(player, cards, "重发")
        if self._top_pool_cleared(top):
            # 实盘里中局收墩不一定伴随阶段横幅；若顶牌玩家池子已空，下一手就是新领头。
            return self._accept(player, cards, "领头（桌面已清空）")
        # 多牌型（池内有残留/识别噪声）旧行为不校验；单牌型走规则引擎
        if len(top[1]) != 1 or len(cards) != 1:
            return self._accept(player, cards, "打出（多牌型，不校验）")
        if beats(cards, top[1], self.config.row_order):
            return self._accept(player, cards, f"打出（压住 {top[0]}）")
        return self._on_violation(player, cards, top)

    def _accept(self, player, cards, how):
        self.state.play(player, cards)
        self.on_table = (player, cards)
        self.hand_no += 1
        self.last_event = f"{player} {how} {cards}（第{self.hand_no}手）"
        self._notify()
        return self.last_event

    def _on_violation(self, player, cards, top):
        top_label, top_cards = top
        prank = next(iter(cards))
        # 含王/鹰的牌永不回滚（王鹰链未全建模，避免误回滚真王炸）
        if prank in ("小王", "大王", "鹰"):
            self.state.play(player, cards)
            self.on_table = (player, cards)
            self.hand_no += 1
            self.last_event = (f"警告：{player} 出 {cards} 压不住 {top_label} "
                               f"{top_cards}（含王鹰，未回滚）")
            self._notify()
            return self.last_event
        # 先查全场是否已空：新一轮可能没被背景线程的 all_cleared 测到（落牌太快）
        if self._pools_all_empty():
            self.state.play(player, cards)
            self.on_table = (player, cards)
            self.hand_no += 1
            self.last_event = f"检测到新一轮（全场已清空），{player} 领头 {cards}"
            self._notify()
            return self.last_event
        if self.auto_correct:
            try:
                self.state.undo_play(player, cards)
            except Exception as e:
                print(f"[回滚失败 {player}] {e}")
            self.last_event = (f"已回滚（疑似识别错误）：{player} 出 {cards} "
                               f"压不住 {top_label} {top_cards}")
        else:
            self.state.play(player, cards)
            self.on_table = (player, cards)
            self.hand_no += 1
            self.last_event = (f"警告：{player} 出 {cards} 压不住 "
                               f"{top_label} {top_cards}（未回滚）")
        self._notify()
        return self.last_event

    # ---------- 桌面状态事件 ----------
    def on_pool_cleared(self, player):
        """某个出牌池稳定变空。若清空的是当前桌面顶牌，说明本墩已收走。"""
        if self.on_table and self.on_table[0] == player:
            if not self.auto_correct:
                self.log.append_clear(player)
            self.on_table = None
            self.last_event = f"桌面顶牌已清空（{player} 牌池回收）"
            self._notify()
            return self.last_event
        return ""

    # ---------- 标红自动复核 ----------
    def _auto_reprobe(self, player, cards, top, note):
        """重抓该玩家池 + 640 精确模型复读，尝试自动修正标红。

        返回 (status, cards, note)，或 None（判定幻影，调用方跳过记录）。
        不可用（无窗口/无锁/无复核模型）时原样返回标红。
        """
        if not self.engine or not hasattr(self.engine, "grab_pool_roi"):
            return STATUS_FLAGGED, cards, note
        got = self._acquire(self.lock, timeout=0.5)
        if got is False:
            return STATUS_FLAGGED, cards, note
        try:
            img = self.engine.grab_pool_roi(player)
        except Exception:
            img = None
        finally:
            if got:
                got.release()
        if img is None or (hasattr(img, "size") and img.size == 0):
            return STATUS_FLAGGED, cards, note
        yolo = getattr(self.engine, "_pool_yolo", None)
        if yolo is None or not hasattr(yolo, "recognize_accurate"):
            return STATUS_FLAGGED, cards, note
        try:
            r = yolo.recognize_accurate(img)
        except Exception as e:
            print(f"[复核] 复读失败: {e}")
            return STATUS_FLAGGED, cards, note
        if r is None:
            return STATUS_FLAGGED, cards, note
        cnt2, _status2 = r
        if not cnt2:
            print(f"[复核] {player} 复读为空：原读 {cards} 判定为幻影，跳过记录")
            return None
        ok, why = rules_check(cnt2, top[1], self.config.row_order)
        if ok:
            print(f"[复核] {player} 自动修正：{cards} → {cnt2}（{why}）")
            return STATUS_OK, cnt2, f"自动复核修正（原读 {cards}）"
        print(f"[复核] {player} 复核仍压不住：{cnt2}（{why}）")
        return STATUS_FLAGGED, cnt2, note + f"（复核 {cnt2} 仍压不住）"

    # ---------- 人工裁决（日志面板） ----------
    def confirm_record(self, uid):
        """确认挂起记录：按识别到的牌型生效。"""
        self.log.confirm(uid)
        self._recompute()
        rec = self.log.get(uid)
        self.last_event = f"已确认 {rec['player']} {rec['cards']}"
        self._notify()
        return self.last_event

    def fix_record(self, uid, cards):
        """修正记录牌型：按压牌链重新判定，通过则生效。"""
        rec = self.log.get(uid)
        cards = {k: v for k, v in cards.items() if v > 0}
        prev = self.log.position_of(uid) - 1
        upto = self.log.records[prev]["uid"] if prev >= 0 else None
        top_before, _ = self.log.replay_chain(upto_uid=upto)
        status, note = self._judge(rec["player"], cards, top_before)
        self.log.fix(uid, cards, status, note)
        self._recompute()
        self.last_event = (f"已修正 {rec['player']} → {cards}（{note}）"
                           + ("" if status == STATUS_OK else "，仍标红挂起"))
        self._notify()
        return self.last_event

    def delete_record(self, uid):
        """删除记录（识别幻影/重复）。"""
        rec = self.log.get(uid)
        self.log.delete(uid)
        self._recompute()
        self.last_event = f"已删除 {rec['player']} {rec['cards']}"
        self._notify()
        return self.last_event

    def insert_record(self, player, cards, before_uid=None, source="manual"):
        """插入漏掉的一手：插到 before_uid 之前（None=追加到末尾），按压牌链判定。"""
        cards = {k: v for k, v in cards.items() if v > 0}
        if not cards:
            return ""
        if before_uid is None:
            upto = self.log.records[-1]["uid"] if self.log.records else None
        else:
            idx = self.log.position_of(before_uid)
            upto = self.log.records[idx - 1]["uid"] if idx > 0 else None
        top_before, _ = self.log.replay_chain(upto_uid=upto)
        status, note = self._judge(player, cards, top_before)
        self.log.insert_before(before_uid, player, cards, source, status, note)
        self._recompute()
        self.last_event = (f"已插入 {player} {cards}（{note}）"
                           + ("" if status == STATUS_OK else "，标红挂起"))
        self._notify()
        return self.last_event

    # ---------- 引擎兜底 ----------
    @staticmethod
    def _acquire(lock, timeout=0.3):
        """带超时的锁获取：主线程绝不因等视觉锁而卡死 UI。

        返回：锁对象=已获取（用完需 release）；None=无锁环境；False=超时未获取。
        """
        if lock is None:
            return None
        try:
            return lock if lock.acquire(timeout=timeout) else False
        except Exception:
            return False

    def _pools_all_empty(self):
        """查最近一次抓屏：全部对手池是否已空（判定新一轮）。"""
        if not self.engine:
            return False
        got = self._acquire(self.lock)
        if got is False:
            return False
        try:
            return bool(self.engine.last_pool) and all(
                not cnt for cnt in self.engine.last_pool.values())
        finally:
            if got:
                got.release()

    def _top_pool_cleared(self, top):
        """桌面顶牌所在池已空：当前顶牌已被收走，后续出牌不应再压它。"""
        if not self.engine:
            return False
        top_label, _top_cards = top
        got = self._acquire(self.lock)
        if got is False:
            return False
        try:
            if not self.engine.last_pool:
                return False
            cnt = self.engine.last_pool.get(top_label)
            return cnt is not None and not cnt
        finally:
            if got:
                got.release()
