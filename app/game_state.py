"""6 人状态机与牌池逻辑。

模块三（GameStateManager）+ 模块一（牌池管理）的核心实现：
  - Player：单个玩家（记录已打出 played；手牌 hand 只有"己"开局可识别）
  - GameStateManager：阶段状态机、出牌加法、买3/买4/进贡转移、锁定开局、重置

约束：所有牌型加减一律使用底层主键（如 "9"），不在此层做黑话翻译。

数据口径（2026-08-03 主播确认）：
  - 对手玩家格子 = 该玩家已打出的张数（初始全 0），因为我们无法知道别人的手牌。
  - "己"列 = 锁定开局时识别到的己方整手牌，视为已知并直接从外部未知牌池剔除。
  - 剩（外部未知牌数）= 初始牌堆 - 己方已知手牌 - 对手已打出，其余都在对手手里。
"""
import copy
from collections import Counter
from enum import IntEnum


class Phase(IntEnum):
    INIT = 0       # 准备阶段：初始配置
    TRANSFER = 1   # 买3/买4/进贡阶段：只接受人工干预
    GAME = 2       # 正式出牌阶段：视觉引擎 + 自动记录


class Player:
    """单个玩家。所有玩家记录已打出（played）；只有"己"维护真实手牌（hand）。"""

    def __init__(self, label: str, hand_dict: dict):
        self.label = label
        self.hand = dict(hand_dict)   # 剩余手牌：仅"己"有意义（开局校准），其余为占位
        self.played = {}              # 已打出：{牌型: 张数}，初始 0
        self.total_played = 0         # 已打出总张数
        self.initial_total = sum(hand_dict.values())  # 本局初始总牌数（买3/进贡时可手动 +1/-1）

    def record_play(self, cards: dict) -> None:
        """记录某人打出的牌（所有玩家都记）。"""
        for key, count in cards.items():
            self.played[key] = self.played.get(key, 0) + count
        self.total_played += sum(cards.values())

    def add_to_hand(self, cards: dict) -> None:
        """收牌（买3/买4/进贡 的收贡方）。"""
        for key, count in cards.items():
            self.hand[key] = self.hand.get(key, 0) + count

    def remove_from_hand(self, cards: dict) -> None:
        """出手牌（买3/买4/进贡 的贡方 / 己方打出）。

        除"己"外手牌只是占位，不足时钳制到 0、不中断流程；"己"锁定时会被视觉校准覆盖。
        """
        for key, count in cards.items():
            self.hand[key] = max(0, self.hand.get(key, 0) - count)

    def calibrate(self, new_hand: dict) -> None:
        """用真实识别结果整体覆盖手牌（锁定开局时校准己方）。"""
        self.hand = dict(new_hand)


class GameStateManager:
    def __init__(self, config):
        self.config = config
        self.labels = config.player_labels
        self.players: list[Player] = []
        self.phase = Phase.INIT
        self._callbacks = []
        self.self_known = False   # 己手牌是否已被视觉校准（校准前不算入剩）
        self.reset()

    # ---- 观察者：数据变化时通知 UI 刷新 ----
    def on_change(self, callback) -> None:
        self._callbacks.append(callback)

    def _notify(self) -> None:
        pool = self.global_remaining()
        for cb in self._callbacks:
            cb(self.players, pool)

    # ---- 初始化 / 重置 ----
    def reset(self) -> None:
        """回到新一局：按初始牌池发占位手牌，进入 TRANSFER（等待买3/进贡人工干预）。"""
        deck = self.config.initial_deck
        total = sum(deck.values())
        if total % len(self.labels) != 0:
            raise ValueError(
                f"初始牌池总数 {total} 不能被 {len(self.labels)} 整除，请检查 config.json")
        self.players = self._deal(deck)
        self.self_known = False
        self.phase = Phase.TRANSFER
        self._notify()

    def _deal(self, deck: dict) -> list[Player]:
        """把每种牌型的总数尽量平均地分给 6 人（保证全局之和 == 初始牌池，断张统计自始精确）。

        注意：这只是占位手牌。锁定开局时"己"会被真实 OCR 结果覆盖，
        其余玩家手牌未知、不参与计算，只记录已打出。
        """
        hands = [dict() for _ in self.labels]
        for key, total in deck.items():
            base, extra = divmod(total, len(self.labels))
            for i in range(len(self.labels)):
                hands[i][key] = base + (1 if i < extra else 0)
        return [Player(label, hand) for label, hand in zip(self.labels, hands)]

    # ---- 人工干预：买3 / 买4 / 进贡 ----
    def transfer(self, src_label: str, dst_label: str, cards: dict) -> None:
        """通用转移：src 出手牌、dst 收牌。买3/买4/进贡都由此实现。"""
        if self.phase == Phase.GAME:
            raise ValueError("已进入出牌阶段，不能手动转移")
        src = self._by_label(src_label)
        dst = self._by_label(dst_label)
        n = sum(cards.values())
        src.remove_from_hand(cards)
        dst.add_to_hand(cards)
        src.initial_total = max(0, src.initial_total - n)
        dst.initial_total = max(0, dst.initial_total + n)
        self._notify()

    def buy3(self, buyer: str, seller: str, count: int = 3) -> None:
        self.transfer(seller, buyer, {"3": count})

    def buy4(self, buyer: str, seller: str, count: int = 4) -> None:
        self.transfer(seller, buyer, {"4": count})

    def pay_tribute(self, giver: str, receiver: str, card_key: str) -> None:
        """进贡（贡大王/小王/2 等，一次一张）。"""
        self.transfer(giver, receiver, {card_key: 1})

    # ---- 正式出牌 ----
    def play(self, player_label: str, cards: dict) -> None:
        """记录某人打出 cards。

        对手列记录实际已出牌；己方手牌一旦校准，整手牌已经在"己"列展示并
        从外部未知牌池扣除，后续己方出牌不再二次累计。
        """
        if self.phase != Phase.GAME:
            raise ValueError("当前不在出牌阶段，请先在控制台点击【锁定开局】")
        if player_label == self.labels[0] and self.self_known:
            return
        player = self._by_label(player_label)
        player.record_play(cards)
        if player_label == self.labels[0]:
            player.remove_from_hand(cards)
        self._notify()

    def undo_play(self, player_label: str, cards: dict) -> None:
        """撤销一次出牌（规则层自动纠错回滚用）：从 played 减回、total_played 减。

        视觉不会读"己"池，回滚只发生在对手；己方已知牌列不参与回滚。
        """
        if self.phase != Phase.GAME:
            raise ValueError("当前不在出牌阶段，无法撤销")
        if player_label == self.labels[0] and self.self_known:
            return
        player = self._by_label(player_label)
        for key, count in cards.items():
            player.played[key] = max(0, player.played.get(key, 0) - count)
        player.total_played = max(0, player.total_played - sum(cards.values()))
        if player_label == self.labels[0]:
            player.add_to_hand(cards)
        self._notify()

    # ---- 锁定开局 ----
    def lock_start(self) -> None:
        """进入正式出牌阶段（视觉引擎会在调用前校准"己"的真实手牌）。"""
        self.phase = Phase.GAME
        self._notify()

    def calibrate_self(self, hand_dict: dict) -> None:
        """用视觉识别的手牌覆盖"己"（labels[0]），供锁定开局后调用。"""
        player = self._by_label(self.labels[0])
        player.calibrate(hand_dict)
        player.played = {k: v for k, v in hand_dict.items() if v > 0}
        player.total_played = sum(player.played.values())
        player.initial_total = player.total_played
        self.self_known = True
        self._notify()

    def adjust_total(self, player_label: str, delta: int) -> None:
        """手动增减某位玩家的总牌数（买3/买4/进贡用）。"""
        player = self._by_label(player_label)
        player.initial_total = max(0, player.initial_total + int(delta))
        self._notify()

    def apply_total_deltas(self, deltas: dict, skip_labels=()) -> None:
        """批量应用买3/买4/进贡的初始总牌数修正（单次刷新 UI）。"""
        skip = set(skip_labels or ())
        changed = False
        for label, delta in (deltas or {}).items():
            d = int(delta or 0)
            if d == 0 or label in skip:
                continue
            try:
                player = self._by_label(label)
            except ValueError:
                continue
            player.initial_total = max(0, player.initial_total + d)
            changed = True
        if changed:
            self._notify()

    def adjust_played(self, player_label: str, key: str, delta: int) -> None:
        """手动增减某位玩家某牌型的已出/已知张数（左键+1 / 右键-1 快捷纠错）。"""
        player = self._by_label(player_label)
        cur = player.played.get(key, 0)
        nxt = max(0, cur + int(delta))
        if nxt == 0:
            player.played.pop(key, None)
        else:
            player.played[key] = nxt
        player.total_played = sum(player.played.values())
        self._notify()

    # ---- 查询 ----
    def snapshot_played(self) -> dict:
        """当前各玩家已出牌快照（出牌日志统一重算的基线）。"""
        return {p.label: Counter(p.played) for p in self.players}

    def restore_played(self, totals: dict) -> None:
        """用日志重算结果整体覆盖各玩家已出牌（日志即真值）。"""
        for player in self.players:
            c = totals.get(player.label, Counter())
            player.played = dict(c)
            player.total_played = sum(c.values())
        self._notify()

    def global_remaining(self) -> dict:
        """剩 = 初始牌堆 - 已知/已出牌（其余都在对手手里，未知）。某牌型为 0 即断张。

        校准后己方整手牌已写入"己"列，所以和对手已出牌走同一套扣减；
        校准前己方占位手牌不写入 played，也就不会误扣。
        """
        out = dict(self.config.initial_deck)
        for player in self.players:
            for key, count in player.played.items():
                out[key] = out.get(key, 0) - count
        return {k: max(0, v) for k, v in out.items()}

    def _by_label(self, label: str) -> Player:
        for player in self.players:
            if player.label == label:
                return player
        raise ValueError(f"未知玩家: {label}")
