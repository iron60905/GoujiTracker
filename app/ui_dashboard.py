"""新版 2×3 牌桌风格记牌器主面板（模块五：DashboardUI）。

布局结构：
  1. 顶栏：左侧【▶ 开始（F6）】【■ 停止】+ 状态胶囊（含遮挡/锁定提示），右侧【重置（F5）】
     - 开始和停止互斥；牌局中开始和停止均禁用；重置后自动回到扫描状态
  2. 16 牌型余牌条：横向展示 鹰→3 的外部未知余牌张数
  3. 2×3 玩家网格：
       上联 | 对门 | 下联
       上家 | 自己 | 下家
     每个玩家卡片顶部标题行：【玩家名   剩 XX      [+1] 总数 [-1]】
       - 点 [+1] / [-1] 调整该玩家总牌数，“剩”按 总牌数 - 已出牌数 - 1（排除底牌 3）联动更新
     下方 4×4 牌面格（只读）：未出灰白底、已出/手牌珊瑚红底 + 右上角橙色张数角标
"""
import tkinter as tk

from .game_state import Phase
from .ui_scale import make_font, sp
from .ui_theme import (
    BG_LEFT_PILL, BG_OCCLUDED, BG_PANEL, BG_REMAIN_BAR, BG_SEAT, BG_SEAT_HEAD,
    BG_STATUS, BG_TOPBAR, BORDER_GOLD, BORDER_LEFT_PILL, BORDER_REMAIN,
    BORDER_SEAT, BORDER_SEAT_HEAD, BORDER_STATUS, BORDER_TOPBAR,
    BTN_MINUS_BG, BTN_MINUS_FG, BTN_MINUS_HOVER, BTN_PLUS_BG, BTN_PLUS_FG,
    BTN_PLUS_HOVER, BTN_PRIMARY_BG, BTN_PRIMARY_FG, BTN_PRIMARY_HOVER,
    BTN_RESET_BG, BTN_RESET_FG, BTN_RESET_HOVER, BTN_STOP_BG, BTN_STOP_FG,
    BTN_STOP_HOVER, CARD_BADGE_BG, CARD_BADGE_FG,
    CARD_BG, CARD_BORDER, CARD_FG_BLUE, CARD_FG_DARK, CARD_FG_RED,
    CARD_PLAYED_BG, CARD_PLAYED_BORDER, CARD_PLAYED_FG_BLUE,
    CARD_PLAYED_FG_DARK, CARD_PLAYED_FG_RED, FG_LEFT_PILL, FG_OCCLUDED,
    FG_SEAT_NAME, FG_STATUS, FG_TOTAL_NUM, REM_KEY_FG, REM_LABEL_FG,
    REM_LOW_FG, REM_OK_FG, REM_ZERO_FG, make_button, set_button_enabled,
)

# 2×3 固定座位布局：(state 中的 player_label, 界面简称)
SEAT_LAYOUT = [
    [("上联邦", "上联"), ("对门", "对门"), ("下联邦", "下联")],
    [("上家", "上家"), ("己", "自己"), ("下家", "下家")],
]

_KEY_REMAIN_RANKS = {"鹰", "大王", "小王", "3"}
_RED_RANKS = {"鹰", "大王", "2"}
_BLUE_RANKS = {"小王", "A"}


def _rank_text_color(rank: str, played: bool) -> str:
    if played:
        if rank in _BLUE_RANKS:
            return CARD_PLAYED_FG_BLUE
        if rank in _RED_RANKS:
            return CARD_PLAYED_FG_RED
        return CARD_PLAYED_FG_DARK
    if rank in _RED_RANKS:
        return CARD_FG_RED
    if rank in _BLUE_RANKS:
        return CARD_FG_BLUE
    return CARD_FG_DARK


class DashboardUI:
    def __init__(
        self,
        root: tk.Tk,
        config,
        parent: tk.Misc = None,
        on_start=None,
        on_stop=None,
        on_reset=None,
        on_adjust_total=None,
        on_license_click=None,
    ):
        self.root = root
        self.config = config
        self.labels = config.player_labels
        self.display = config.display_names
        self.row_order = config.row_order
        self._on_start = on_start
        self._on_stop = on_stop
        self._on_reset = on_reset
        self._on_adjust_total = on_adjust_total
        self._on_license_click = on_license_click

        if parent is None:
            self.win = tk.Toplevel(root)
            self.win.title("桌面图像统计工具")
            self.win.attributes("-topmost", True)
            self.win.configure(bg=BG_PANEL)
        else:
            self.win = parent
            self.win.configure(bg=BG_PANEL)

        # 状态提示缓存
        self._occluded = False
        self._occluded_text = ""
        self._idle_status = "未开局 · 点击开始扫描"
        self._lock_notice = ""
        self._scanning = False
        self._banner_seen = False
        self._last_phase = Phase.TRANSFER
        self._last_self_known = False

        # 控件引用
        self.start_btn = None
        self.stop_btn = None
        self.reset_btn = None
        self.status_lbl = None
        self.license_lbl = None
        self.remain_val_labels = {}   # rank -> Label
        self.seat_left_labels = {}    # player_label -> Label ("剩 XX")
        self.seat_total_labels = {}   # player_label -> Label ("52")
        self.card_cells = {}          # player_label -> {rank: (frame, rank_lbl, badge_lbl)}

        # 字体
        self._font_btn = make_font(root, "Microsoft YaHei UI", 10, "bold")
        self._font_status = make_font(root, "Microsoft YaHei UI", 9)
        self._font_rem_rank = make_font(root, "Microsoft YaHei UI", 8)
        self._font_rem_num = make_font(root, "Microsoft YaHei UI", 11, "bold")
        self._font_seat_name = make_font(root, "Microsoft YaHei UI", 10, "bold")
        self._font_left_pill = make_font(root, "Microsoft YaHei UI", 9, "bold")
        self._font_adj_btn = make_font(root, "Microsoft YaHei UI", 8, "bold")
        self._font_total = make_font(root, "Microsoft YaHei UI", 10, "bold")
        self._font_card_lg = make_font(root, "Microsoft YaHei UI", 13, "bold")
        self._font_card_sm = make_font(root, "Microsoft YaHei UI", 10, "bold")
        self._font_badge = make_font(root, "Microsoft YaHei UI", 8, "bold")

        self._build()

    def _build(self) -> None:
        # 金边外框容器
        shell = tk.Frame(
            self.win,
            bg=BG_PANEL,
            highlightthickness=2,
            highlightbackground=BORDER_GOLD,
            highlightcolor=BORDER_GOLD,
            bd=0,
        )
        shell.pack(fill="both", expand=True)

        self._build_topbar(shell)
        self._build_remain_bar(shell)
        self._build_seats_grid(shell)

    def _build_topbar(self, parent: tk.Misc) -> None:
        bar = tk.Frame(parent, bg=BG_TOPBAR, bd=0)
        bar.pack(fill="x")

        inner = tk.Frame(bar, bg=BG_TOPBAR)
        inner.pack(fill="x", padx=sp(10), pady=sp(7))

        # 左侧：开始按钮 + 停止按钮 + 状态胶囊
        left = tk.Frame(inner, bg=BG_TOPBAR)
        left.pack(side="left")

        self.start_btn = make_button(
            left,
            "▶ 开始（F6）",
            self._handle_start,
            font=self._font_btn,
            bg=BTN_PRIMARY_BG,
            hover_bg=BTN_PRIMARY_HOVER,
            fg=BTN_PRIMARY_FG,
            padx=sp(12),
            pady=sp(4),
        )
        self.start_btn.pack(side="left")

        self.stop_btn = make_button(
            left,
            "■ 停止",
            self._handle_stop,
            font=self._font_btn,
            bg=BTN_STOP_BG,
            hover_bg=BTN_STOP_HOVER,
            fg=BTN_STOP_FG,
            padx=sp(12),
            pady=sp(4),
        )
        self.stop_btn.pack(side="left", padx=(sp(6), 0))
        set_button_enabled(self.stop_btn, False)

        self.status_lbl = tk.Label(
            left,
            text=self._idle_status,
            font=self._font_status,
            bg=BG_STATUS,
            fg=FG_STATUS,
            padx=sp(10),
            pady=sp(3),
            highlightthickness=1,
            highlightbackground=BORDER_STATUS,
            bd=0,
        )
        self.status_lbl.pack(side="left", padx=(sp(8), 0))

        # 右侧：授权状态胶囊（启用卡密模式时显示） + 重置按钮
        right = tk.Frame(inner, bg=BG_TOPBAR)
        right.pack(side="right")

        self.reset_btn = make_button(
            right,
            "重置（F5）",
            self._handle_reset,
            font=self._font_btn,
            bg=BTN_RESET_BG,
            hover_bg=BTN_RESET_HOVER,
            fg=BTN_RESET_FG,
            padx=sp(12),
            pady=sp(4),
        )
        self.reset_btn.pack(side="right")

        if self._on_license_click is not None:
            self.license_lbl = tk.Label(
                right,
                text="",
                font=self._font_status,
                bg=BG_STATUS,
                fg=FG_LEFT_PILL,
                padx=sp(8),
                pady=sp(3),
                highlightthickness=1,
                highlightbackground=BORDER_STATUS,
                bd=0,
                cursor="hand2",
            )
            self.license_lbl.bind("<Button-1>", lambda _e: self._on_license_click())
            self.license_lbl.pack(side="right", padx=(0, sp(8)))

        # 顶栏底部分割线
        tk.Frame(parent, bg=BORDER_TOPBAR, height=1).pack(fill="x")

    def set_license_status(self, text: str, warning: bool = False) -> None:
        """更新顶栏授权到期信息；临近到期时以暖色提醒。"""
        if self.license_lbl is None:
            return
        self.license_lbl.configure(
            text=text,
            fg=FG_OCCLUDED if warning else FG_LEFT_PILL,
            highlightbackground=BORDER_GOLD if warning else BORDER_STATUS,
        )

    def _build_remain_bar(self, parent: tk.Misc) -> None:
        bar = tk.Frame(parent, bg=BG_REMAIN_BAR, padx=sp(6), pady=sp(5))
        bar.pack(fill="x")

        for col, key in enumerate(self.row_order):
            bar.grid_columnconfigure(col, weight=1, uniform="rem")
            cell = tk.Frame(bar, bg=BG_REMAIN_BAR)
            cell.grid(row=0, column=col, sticky="nsew", padx=sp(1))

            tk.Label(
                cell,
                text=self.display.get(key, key),
                font=self._font_rem_rank,
                bg=BG_REMAIN_BAR,
                fg=REM_LABEL_FG,
            ).pack(side="top")

            val_lbl = tk.Label(
                cell,
                text="0",
                font=self._font_rem_num,
                bg=BG_REMAIN_BAR,
                fg=REM_OK_FG,
            )
            val_lbl.pack(side="top")
            self.remain_val_labels[key] = val_lbl

        tk.Frame(parent, bg=BORDER_REMAIN, height=1).pack(fill="x")

    def _build_seats_grid(self, parent: tk.Misc) -> None:
        grid = tk.Frame(parent, bg=BG_PANEL, padx=sp(8), pady=sp(8))
        grid.pack(fill="both", expand=True)

        for r in range(2):
            grid.grid_rowconfigure(r, weight=1, uniform="seat_row")
        for c in range(3):
            grid.grid_columnconfigure(c, weight=1, uniform="seat_col")

        for r_idx, row_seats in enumerate(SEAT_LAYOUT):
            for c_idx, (label, short_name) in enumerate(row_seats):
                box = self._build_seat_box(grid, label, short_name)
                box.grid(
                    row=r_idx,
                    column=c_idx,
                    sticky="nsew",
                    padx=sp(4),
                    pady=sp(4),
                )

    def _build_seat_box(self, parent: tk.Misc, label: str, short_name: str) -> tk.Frame:
        box = tk.Frame(
            parent,
            bg=BG_SEAT,
            highlightthickness=1,
            highlightbackground=BORDER_SEAT,
            highlightcolor=BORDER_SEAT,
            bd=0,
        )

        # ---- 标题行：【上联   剩 52      [+1] 52 [-1]】 ----
        head = tk.Frame(box, bg=BG_SEAT_HEAD, padx=sp(7), pady=sp(5))
        head.pack(fill="x")

        left = tk.Frame(head, bg=BG_SEAT_HEAD)
        left.pack(side="left")

        tk.Label(
            left,
            text=short_name,
            font=self._font_seat_name,
            bg=BG_SEAT_HEAD,
            fg=FG_SEAT_NAME,
        ).pack(side="left")

        left_lbl = tk.Label(
            left,
            text="剩 51",
            font=self._font_left_pill,
            bg=BG_LEFT_PILL,
            fg=FG_LEFT_PILL,
            padx=sp(6),
            pady=sp(1),
            highlightthickness=1,
            highlightbackground=BORDER_LEFT_PILL,
            bd=0,
        )
        left_lbl.pack(side="left", padx=(sp(6), 0))
        self.seat_left_labels[label] = left_lbl

        right = tk.Frame(head, bg=BG_SEAT_HEAD)
        right.pack(side="right")

        make_button(
            right,
            "+1",
            lambda lab=label: self._handle_adjust_total(lab, 1),
            font=self._font_adj_btn,
            bg=BTN_PLUS_BG,
            hover_bg=BTN_PLUS_HOVER,
            fg=BTN_PLUS_FG,
            padx=sp(5),
            pady=sp(1),
        ).pack(side="left")

        total_lbl = tk.Label(
            right,
            text="52",
            font=self._font_total,
            bg=BG_SEAT_HEAD,
            fg=FG_TOTAL_NUM,
            width=3,
            anchor="center",
        )
        total_lbl.pack(side="left", padx=sp(2))
        self.seat_total_labels[label] = total_lbl

        make_button(
            right,
            "-1",
            lambda lab=label: self._handle_adjust_total(lab, -1),
            font=self._font_adj_btn,
            bg=BTN_MINUS_BG,
            hover_bg=BTN_MINUS_HOVER,
            fg=BTN_MINUS_FG,
            padx=sp(5),
            pady=sp(1),
        ).pack(side="left")

        tk.Frame(box, bg=BORDER_SEAT_HEAD, height=1).pack(fill="x")

        # ---- 4×4 牌面格（只读） ----
        cards_wrap = tk.Frame(box, bg=BG_SEAT, padx=sp(5), pady=sp(5))
        cards_wrap.pack(fill="both", expand=True)

        for r in range(4):
            cards_wrap.grid_rowconfigure(r, weight=1, uniform="card_r")
        for c in range(4):
            cards_wrap.grid_columnconfigure(c, weight=1, uniform="card_c")

        self.card_cells[label] = {}
        cell_w = sp(56)
        cell_h = sp(40)

        for idx, key in enumerate(self.row_order):
            disp = self.display.get(key, key)
            r_pos, c_pos = divmod(idx, 4)

            cell = tk.Frame(
                cards_wrap,
                bg=CARD_BG,
                width=cell_w,
                height=cell_h,
                highlightthickness=1,
                highlightbackground=CARD_BORDER,
                highlightcolor=CARD_BORDER,
                bd=0,
            )
            cell.grid(row=r_pos, column=c_pos, sticky="nsew", padx=sp(2), pady=sp(2))
            cell.pack_propagate(False)
            cell.grid_propagate(False)

            font_rank = self._font_card_sm if len(disp) >= 2 else self._font_card_lg
            rank_lbl = tk.Label(
                cell,
                text=disp,
                font=font_rank,
                bg=CARD_BG,
                fg=_rank_text_color(key, False),
                bd=0,
            )
            rank_lbl.place(relx=0.5, rely=0.5, anchor="center")

            badge_lbl = tk.Label(
                cell,
                text="",
                font=self._font_badge,
                bg=CARD_BADGE_BG,
                fg=CARD_BADGE_FG,
                padx=sp(4),
                pady=0,
                bd=0,
            )
            # 初始未出，不显示角标
            self.card_cells[label][key] = (cell, rank_lbl, badge_lbl)

        return box

    # ---- 按钮回调 ----
    def _handle_start(self) -> None:
        if self._on_start:
            self._on_start()

    def _handle_stop(self) -> None:
        if self._on_stop:
            self._on_stop()

    def _handle_reset(self) -> None:
        if self._on_reset:
            self._on_reset()

    def _handle_adjust_total(self, label: str, delta: int) -> None:
        if self._on_adjust_total:
            self._on_adjust_total(label, delta)

    # ---- 外部状态接口 ----
    def set_scanning(self, scanning: bool, banner_seen: bool = False) -> None:
        self._scanning = bool(scanning)
        self._banner_seen = bool(banner_seen) if scanning else False
        if scanning:
            self._lock_notice = ""
        self._update_status_bar()

    def set_idle_status(self, text: str) -> None:
        self._idle_status = text
        self._lock_notice = ""
        self._update_status_bar()

    def show_lock_notes(self, notes) -> None:
        """非模态展示锁定过程中的重要提示（如超时/失败），不影响正常识别状态。"""
        joined = " ".join(str(n) for n in (notes or []))
        if "失败" in joined or "未检测到" in joined or "跳过覆盖" in joined:
            short = str(notes[0]) if notes else joined
            if len(short) > 36:
                short = short[:36] + "…"
            self._lock_notice = short
        else:
            self._lock_notice = ""
        self._update_status_bar()

    def show_occluded(self, occluded: bool, names: str = "") -> None:
        """显示/隐藏“游戏窗口被遮挡”状态提示（不改变窗口尺寸）。"""
        self._occluded = bool(occluded)
        if occluded:
            suffix = f"（{names}）" if names else ""
            self._occluded_text = f"⛔ 画面被遮挡，识别已暂停{suffix}"
        else:
            self._occluded_text = ""
        self._update_status_bar()

    def _update_status_bar(self) -> None:
        if self.status_lbl is None or self.start_btn is None:
            return
        in_game = self._last_phase == Phase.GAME

        # 按钮互斥与牌局中禁用规则：
        #   - 牌局中：开始禁用、停止禁用（只能点重置结束本局并重新扫描）
        #   - 扫描中：开始禁用、停止启用
        #   - 已停止/未开局：开始启用、停止禁用
        if in_game:
            self.start_btn.config(text="● 记牌中")
            set_button_enabled(self.start_btn, False)
            set_button_enabled(self.stop_btn, False)
        elif self._scanning:
            self.start_btn.config(text="▶ 开始（F6）")
            set_button_enabled(self.start_btn, False)
            set_button_enabled(self.stop_btn, True)
        else:
            self.start_btn.config(text="▶ 开始（F6）")
            set_button_enabled(self.start_btn, True)
            set_button_enabled(self.stop_btn, False)

        if self._occluded:
            self.status_lbl.config(
                text=self._occluded_text,
                bg=BG_OCCLUDED,
                fg=FG_OCCLUDED,
                highlightbackground=FG_OCCLUDED,
            )
            return

        if self._lock_notice:
            self.status_lbl.config(
                text=self._lock_notice,
                bg=BG_OCCLUDED,
                fg=FG_OCCLUDED,
                highlightbackground=BORDER_STATUS,
            )
            return

        if in_game:
            txt = "出牌阶段 · 实时记牌中" if self._last_self_known else "出牌阶段 · 手牌校准中…"
        elif self._scanning:
            txt = "检测到【发牌中】· 等待开局…" if self._banner_seen else "扫描中 · 等待【发牌中】横幅…"
        else:
            txt = self._idle_status
        self.status_lbl.config(
            text=txt,
            bg=BG_STATUS,
            fg=FG_STATUS,
            highlightbackground=BORDER_STATUS,
        )

    # ---- 数据刷新 ----
    def refresh(self, players, remaining_pool: dict, self_known: bool = False, phase=None) -> None:
        """根据最新玩家状态与全局余牌池刷新全部 UI。"""
        if phase is not None:
            self._last_phase = phase
        self._last_self_known = bool(self_known)
        self._update_status_bar()

        # 1. 顶部 16 牌型余牌条
        for key in self.row_order:
            val = int(remaining_pool.get(key, 0))
            if val == 0:
                fg = REM_ZERO_FG
            elif key in _KEY_REMAIN_RANKS:
                fg = REM_KEY_FG
            elif val <= 4:
                fg = REM_LOW_FG
            else:
                fg = REM_OK_FG
            lbl = self.remain_val_labels.get(key)
            if lbl is not None:
                lbl.config(text=str(val), fg=fg)

        # 2. 6 个玩家卡片
        by_label = {p.label: p for p in players}
        for label, cells in self.card_cells.items():
            player = by_label.get(label)
            if player is None:
                continue

            total = int(getattr(player, "initial_total", 52))
            # 剩余牌数额外减 1，把底牌 3 排除在外（更符合实战习惯）
            left = max(0, total - int(player.total_played) - 1)
            self.seat_total_labels[label].config(text=str(total))
            self.seat_left_labels[label].config(text=f"剩 {left}")

            for key, (cell, rank_lbl, badge_lbl) in cells.items():
                cnt = int(player.played.get(key, 0))
                played = cnt > 0
                bg = CARD_PLAYED_BG if played else CARD_BG
                border = CARD_PLAYED_BORDER if played else CARD_BORDER
                fg = _rank_text_color(key, played)

                cell.config(
                    bg=bg,
                    highlightbackground=border,
                    highlightcolor=border,
                )
                rank_lbl.config(bg=bg, fg=fg)
                if played:
                    badge_lbl.config(text=str(cnt))
                    badge_lbl.place(relx=1.0, rely=0.0, anchor="ne", x=-1, y=1)
                else:
                    badge_lbl.place_forget()
