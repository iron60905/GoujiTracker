"""出牌日志：日志即真值（event sourcing，仅内存、仅当前轮）。

记录两种条目：
  - play：一手出牌 {uid, kind, player, cards, source, status, note}
      status=ok       已生效（参与计数与压牌链）
      status=flagged  标红挂起（人工裁决前不计数、不进链）
  - clear：某玩家牌池回收（打断压牌链，不参与计数）

计数结果 = 锁定基线（state.snapshot_played）+ 日志中已生效 play 重放。
修正操作（确认/改/删/插）全部落在此层，调用方改完后统一重放。
"""
from collections import Counter

from .gouji_rules import check as rules_check

STATUS_OK = "ok"
STATUS_FLAGGED = "flagged"


class PlayLog:
    def __init__(self, row_order):
        self.row_order = list(row_order)
        self.records = []      # 按时间顺序；uid 单调不回收，位置即显示序号
        self._next_uid = 1

    # ---------- 写操作 ----------
    def _new(self, kind, player, cards, source, status, note):
        rec = {"uid": self._next_uid, "kind": kind, "player": player,
               "cards": dict(cards or {}), "source": source,
               "status": status, "note": note or ""}
        self._next_uid += 1
        return rec

    def append_play(self, player, cards, source, status, note=""):
        rec = self._new("play", player, cards, source, status, note)
        self.records.append(rec)
        return rec

    def append_clear(self, player):
        rec = self._new("clear", player, {}, "vision", STATUS_OK, "牌池回收")
        self.records.append(rec)
        return rec

    def get(self, uid):
        for rec in self.records:
            if rec["uid"] == uid:
                return rec
        raise KeyError(f"日志中不存在 uid={uid}")

    def position_of(self, uid):
        for i, rec in enumerate(self.records):
            if rec["uid"] == uid:
                return i
        raise KeyError(f"日志中不存在 uid={uid}")

    def insert_before(self, before_uid, player, cards, source, status, note=""):
        """插入到 before_uid 之前；before_uid=None 追加到末尾（最新）。"""
        rec = self._new("play", player, cards, source, status, note)
        if before_uid is None:
            self.records.append(rec)
        else:
            self.records.insert(self.position_of(before_uid), rec)
        return rec

    def confirm(self, uid):
        """确认挂起记录：按原牌生效。"""
        rec = self.get(uid)
        rec["status"] = STATUS_OK
        rec["note"] = "人工确认" + (f"（{rec['note']}）" if rec["note"] else "")

    def fix(self, uid, cards, status, note=""):
        """修正记录牌型；status 由调用方按压牌链重新判定。"""
        rec = self.get(uid)
        rec["cards"] = dict(cards or {})
        rec["status"] = status
        rec["note"] = note or "人工修正"

    def delete(self, uid):
        self.records.pop(self.position_of(uid))

    def clear(self):
        self.records = []

    # ---------- 读/重放 ----------
    def played_totals(self, labels):
        """已生效 play 的每玩家累计 {label: Counter}。"""
        totals = {label: Counter() for label in labels}
        for rec in self.records:
            if rec["kind"] == "play" and rec["status"] == STATUS_OK:
                totals[rec["player"]] += Counter(rec["cards"])
        return totals

    def replay_chain(self, upto_uid=None):
        """按顺序重放日志 → (top, notes)。

        top：当前桌面顶牌 (player, dict) 或 None；
        notes：{uid: 备注}，挂起记录不参与链。
        upto_uid：只重放到该记录为止（含），用于插入/修正时的链定位。
        """
        top = None
        notes = {}
        for rec in self.records:
            if upto_uid is not None and rec["uid"] > upto_uid:
                break
            if rec["kind"] == "clear":
                if top and top[0] == rec["player"]:
                    top = None
                notes[rec["uid"]] = "牌池回收"
                continue
            if rec["status"] != STATUS_OK:
                notes[rec["uid"]] = "[挂起] 待确认"
                continue
            if top is None:
                top = (rec["player"], dict(rec["cards"]))
                notes[rec["uid"]] = "领头"
            elif top[0] == rec["player"]:
                top = (rec["player"], dict(rec["cards"]))
                notes[rec["uid"]] = "重发"
            else:
                prev = top
                ok, why = rules_check(rec["cards"], top[1], self.row_order)
                top = (rec["player"], dict(rec["cards"]))
                notes[rec["uid"]] = (f"压 {prev[0]}（{why}）" if ok
                                     else f"[压不住] {prev[0]}（{why}）")
        return top, notes
