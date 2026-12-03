"""压牌规则判定引擎（六人桌标准规则）。

纯函数模块：hand_info() 拆解手牌、check() 压牌判定（返回是否合法+理由）、
beats()/explain() 便捷包装。牌点序来自 config.row_order（鹰>大王>小王>2>A>…>3）。

规则要点：
  1. 手牌拆解 = 花牌(王/鹰，独立计) + 主牌组(同点数 n 张) + 挂 2(万能，并入
     主牌组按主牌点数算)。一手牌不得含两个不同普通点数组（判非法）。
  2. 万能 2 只能代表 2~3 的普通牌点：不能代表王/鹰，不能杀花牌。
  3. 目标无花牌（纯牌 n×r）：张数严格相等，且每张牌都大于 r。
     主牌点为 2 时只有真实王/鹰能压（6 个 2 只能被 6 张王/鹰压）。
  4. 目标含花牌：拆开逐项压 ——
     先逐花杀（只许真实王/鹰，张数可膨胀）：
       杀 1 小王：大王×1 / 鹰×1 / 小王×2
       杀 1 大王：鹰×1 / 大王×2 / 小王×3
       杀 1 鹰  ：鹰×2 / 大王×3
       小王永远杀不了鹰
     再主牌组对主牌组：张数严格相等 + 每张大于主牌点数（王/鹰可当大牌压主牌组）。
  5. 没有"对子/炸"概念：目标里的每张花牌都逐个杀。
  6. 同人连续出牌 = 重发不校验（调用方负责，本模块不处理）。
"""
from itertools import combinations

JOKERS = ("鹰", "大王", "小王")

# 杀花表：目标单张花牌 → 可杀它的 (牌型, 张数) 组合
KILLS = {
    "小王": (("大王", 1), ("鹰", 1), ("小王", 2)),
    "大王": (("鹰", 1), ("大王", 2), ("小王", 3)),
    "鹰":   (("鹰", 2), ("大王", 3)),
}


def hand_info(hand):
    """拆解一手牌 → (jokers, base_rank, base_n) 或 None（非法牌型）。

    jokers：真实王/鹰列表（未排序）；base_rank：主牌点数（纯花牌手为 None）；
    base_n：主牌组张数（普通牌 + 万能 2 的合计，2 并入主牌组）。
    """
    jokers = []
    for k in JOKERS:
        jokers.extend([k] * int(hand.get(k, 0) or 0))
    twos = int(hand.get("2", 0) or 0)
    normal = [(k, v) for k, v in hand.items()
              if k not in JOKERS and k != "2" and v > 0]
    if len(normal) > 1:
        return None  # 两个不同普通点数组 = 非法牌型
    base_rank = normal[0][0] if normal else ("2" if twos else None)
    base_n = (normal[0][1] if normal else 0) + twos
    return jokers, base_rank, base_n


def _kill_desc(t0):
    return "/".join(f"{rk}×{n}" for rk, n in KILLS[t0])


def check(play, top, row_order):
    """play 能否压住 top。返回 (ok: bool, reason: str)。

    play/top 为 {牌型: 张数}（Counter 或 dict）；row_order 为牌点序（大→小）。
    """
    tp = hand_info(top)
    pp = hand_info(play)
    if tp is None:
        return False, "目标手牌非法（含两个普通点数组）"
    if pp is None:
        return False, "出牌非法（含两个普通点数组）"
    tj, tr, tn = tp
    pj, pr, pn = pp
    rank = {k: i for i, k in enumerate(row_order)}

    def card_gt(k):
        """单张 k 能否压过主牌点 tr（王/鹰恒能；2 只能压 A..3）。"""
        if k in JOKERS:
            return True
        return rank[k] < rank[tr]

    # ---- 目标无花牌：纯牌规则 ----
    if not tj:
        if sum(play.values()) != sum(top.values()):
            return False, (f"张数不符（{sum(play.values())}"
                           f"≠{sum(top.values())}）")
        if tr is None:
            return False, "空手"
        weak = [k for k, v in play.items() for _ in range(v) if not card_gt(k)]
        if weak:
            return False, f"{weak[0]} 压不住 {tr}"
        return True, f"每张都大于 {tr}"

    # ---- 目标含花牌：逐花杀 + 主牌组 ----
    def kill(rt, rp):
        """rt=剩余待杀花牌，rp=剩余可用真实王/鹰（升序牌点）。"""
        if not rt:
            if len(rp) + pn != tn:
                return (False, f"主牌组张数 {len(rp) + pn}≠{tn}")
            weak = [k for k in rp if not card_gt(k)]
            if weak:
                return (False, f"剩余 {weak[0]} 压不住主牌 {tr}")
            return (True, "杀花 + 主牌组压住")
        t0 = rt[0]
        for rk, n in KILLS[t0]:
            idx = [i for i, x in enumerate(rp) if x == rk]
            for comb in combinations(idx, n):
                rest = [rp[i] for i in range(len(rp)) if i not in comb]
                ok, why = kill(rt[1:], rest)
                if ok:
                    return (True, why)
        return (False, f"{t0} 未被杀（需 {_kill_desc(t0)}）")

    pj_sorted = sorted(pj, key=lambda k: rank[k])
    return kill(tj, pj_sorted)


def beats(play, top, row_order):
    """play 能否压住 top（布尔，兼容旧调用）。"""
    return check(play, top, row_order)[0]


def explain(play, top, row_order):
    """压牌判定 + 可读理由（日志面板标红备注用）。"""
    ok, why = check(play, top, row_order)
    return ("压住：" if ok else "压不住：") + why
