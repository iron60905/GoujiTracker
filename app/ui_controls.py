"""控制台面板（模块四：InterventionUI 的第一阶段占位）。

当前提供手工验证状态机所需的全部操作：
  - 出牌日志面板：标红裁决（确认/修改/删除/插入），日志即真值
  - 手动转移：买3 / 买4 / 进贡的通用录入（从→到→牌→数量）
  - 锁定开局 / 重置牌局
  - 训练素材采集：保存当前 5 个出牌池 ROI PNG

第二阶段在此接入：键盘快捷键监听（keyboard 库）+ 悬浮小面板，
并把“买3/买4/进贡”固化成对应规则对话框。
"""
import threading
import tkinter as tk
from collections import Counter
from tkinter import messagebox, ttk

from . import seat_icons
from .play_log import STATUS_FLAGGED
from .ui_scale import fsize, make_font, on_scale_change, sp
from .ui_theme import (
    BG_HEADER, BG_PANEL, BTN_DANGER_BG, BTN_DANGER_FG, BTN_DANGER_HOVER,
    BTN_OK_BG, BTN_OK_FG, BTN_OK_HOVER, BTN_PRIMARY_BG, BTN_PRIMARY_FG,
    BTN_PRIMARY_HOVER, BTN_SEC_BG, BTN_SEC_FG, BTN_SEC_HOVER, LOG_BG,
    LOG_CLEAR_FG, LOG_FLAG_FG, LOG_SEL_BG, LOG_SEL_FG, LOG_Z0, LOG_Z1,
    TEXT_GOLD, TEXT_MAIN, TEXT_SUB, make_button,
)


class ControlPanel:
    def __init__(self, root: tk.Tk, state, dashboard,
                 lock_handler=None, reset_handler=None, rule_engine=None,
                 recorder=None, sample_handler=None, parent: tk.Misc = None,
                 on_layout_change=None):
        self.root = root
        self.state = state
        self.dashboard = dashboard
        self.lock_handler = lock_handler   # 视觉校准 + 锁定（无则退回纯状态机锁定）
        self.reset_handler = reset_handler  # 视觉基线复位（无则只重置状态机）
        self.rule_engine = rule_engine     # 规则层（手动出牌也走它，可 None）
        self.recorder = recorder           # 录屏器（可 None）
        self.sample_handler = sample_handler  # 训练素材采集（可 None）
        self.on_layout_change = on_layout_change  # 收起/展开切换后通知主窗口刷新锁定尺寸
        self._sampling = False

        if parent is None:
            self.win = tk.Toplevel(root)
            self.win.title("桌面图像统计工具 - 控制台")
            self.win.attributes("-topmost", True)
        else:
            self.win = parent

        self._build()
        # 收起/展开状态 + 对手标签（紧凑总出牌行用）
        self._dashboard_collapsed = False
        self._zebra = 0
        self._opponent_labels = [l for l in self.state.labels
                                 if l != self.state.labels[0]]
        self.state.on_change(lambda players, pool: self._refresh_compact(players))
        self._refresh_compact(self.state.players)
        # 快捷键：F5 重置 / F6 锁定开局 / F8 采样 / F9 录屏（需合并后主窗口有焦点）
        self.win.winfo_toplevel().bind("<F5>", lambda e: self._reset())
        self.win.winfo_toplevel().bind("<F6>", lambda e: self._lock())
        self.win.winfo_toplevel().bind("<F8>", lambda e: self._capture_sample())
        self.win.winfo_toplevel().bind("<F9>", lambda e: self._toggle_record())
        self.refresh_rule_status()
        self._update_record_btn()

    def _build(self) -> None:
        self.win.configure(bg=BG_PANEL)
        self.win.grid_columnconfigure(0, weight=1)
        self.win.grid_columnconfigure(1, weight=1)
        self.win.grid_columnconfigure(2, weight=1)

        row = 0
        self._font_sec = make_font(self.root, "Microsoft YaHei UI", 10, "bold")
        self._font_btn = make_font(self.root, "Microsoft YaHei UI", 9, "bold")
        self._font_main_btn = make_font(self.root, "Microsoft YaHei UI", 10, "bold")
        self._font_log = make_font(self.root, "Microsoft YaHei UI", 10)

        # ---- 遮挡状态提示（默认隐藏） ----
        self.occluded_var = tk.StringVar(value="")
        self.occluded_lbl = tk.Label(
            self.win, textvariable=self.occluded_var,
            font=self._font_sec, bg="#3f1f28", fg="#fca5a5",
            anchor="w", justify="left", padx=sp(8), pady=sp(4))

        # ---- 顶部主操作：锁定开局（醒目翡翠绿主按钮） ----
        make_button(
            self.win, "▶ 锁定开局（F6）", self._lock,
            font=self._font_main_btn,
            bg=BTN_PRIMARY_BG, hover_bg=BTN_PRIMARY_HOVER, fg=BTN_PRIMARY_FG,
            padx=sp(10), pady=sp(7),
        ).grid(row=row, column=0, columnspan=3, sticky="we",
               padx=sp(8), pady=(sp(8), sp(4)))
        row += 1

        # ---- 次要流程控制并排：手动转移 + 重置牌局 ----
        sub_bar = tk.Frame(self.win, bg=BG_PANEL)
        sub_bar.grid(row=row, column=0, columnspan=3, sticky="we",
                     padx=sp(8), pady=(0, sp(6)))
        sub_bar.grid_columnconfigure(0, weight=1)
        sub_bar.grid_columnconfigure(1, weight=1)
        make_button(
            sub_bar, "买3/进贡转移…", self._open_transfer,
            font=self._font_btn, padx=sp(6), pady=sp(5),
        ).grid(row=0, column=0, sticky="we", padx=(0, sp(3)))
        make_button(
            sub_bar, "重置牌局（F5）", self._reset,
            font=self._font_btn, padx=sp(6), pady=sp(5),
        ).grid(row=0, column=1, sticky="we", padx=(sp(3), 0))
        row += 1

        # ---- 出牌日志（现代暗色卡片） ----
        self.log_title_var = tk.StringVar(value="出牌日志（红=待裁决）")
        tk.Label(self.win, textvariable=self.log_title_var,
                 font=self._font_sec, bg=BG_PANEL, fg=TEXT_SUB,
                 anchor="w").grid(row=row, column=0, columnspan=3, sticky="w",
                                  padx=sp(8), pady=(sp(2), sp(3)))
        row += 1

        # Treeview 暗色主题：行内显示座位六角花图标 + 牌组文字；深色斑马纹
        self._log_style = ttk.Style()
        try:
            self._log_style.theme_use("clam")
        except Exception:
            pass
        self._log_style.configure(
            "Log.Treeview",
            background=LOG_BG,
            fieldbackground=LOG_BG,
            foreground=TEXT_MAIN,
            borderwidth=0,
            relief="flat",
            rowheight=sp(32),
            font=self._font_log,
        )
        self._log_style.map(
            "Log.Treeview",
            background=[("selected", LOG_SEL_BG)],
            foreground=[("selected", LOG_SEL_FG)],
        )
        on_scale_change(lambda _s: self._log_style.configure(
            "Log.Treeview", rowheight=sp(32)))

        log_wrap = tk.Frame(self.win, bg=BG_HEADER, padx=1, pady=1)
        log_wrap.grid(row=row, column=0, columnspan=3, sticky="nsew",
                      padx=sp(8), pady=(0, sp(4)))
        self.win.grid_rowconfigure(row, weight=1)

        self.log_list = ttk.Treeview(
            log_wrap, style="Log.Treeview", show="tree",
            selectmode="browse", height=12)
        self.log_list.tag_configure("flagged", foreground=LOG_FLAG_FG, background="#2d1922")
        self.log_list.tag_configure("clear", foreground=LOG_CLEAR_FG)
        self.log_list.tag_configure("z0", background=LOG_Z0)
        self.log_list.tag_configure("z1", background=LOG_Z1)
        self.log_list.pack(fill="both", expand=True)
        row += 1

        # 日志操作按钮栏（4 个等宽扁平按钮）
        log_btns = tk.Frame(self.win, bg=BG_PANEL)
        log_btns.grid(row=row, column=0, columnspan=3, sticky="we",
                      padx=sp(8), pady=(0, sp(6)))
        for c in range(4):
            log_btns.grid_columnconfigure(c, weight=1)
        make_button(
            log_btns, "确认", self._log_confirm, font=self._font_btn,
            bg=BTN_OK_BG, hover_bg=BTN_OK_HOVER, fg=BTN_OK_FG,
            padx=sp(4), pady=sp(4),
        ).grid(row=0, column=0, sticky="we", padx=(0, sp(2)))
        make_button(
            log_btns, "修改", self._log_fix, font=self._font_btn,
            padx=sp(4), pady=sp(4),
        ).grid(row=0, column=1, sticky="we", padx=sp(2))
        make_button(
            log_btns, "删除", self._log_delete, font=self._font_btn,
            bg=BTN_DANGER_BG, hover_bg=BTN_DANGER_HOVER, fg=BTN_DANGER_FG,
            padx=sp(4), pady=sp(4),
        ).grid(row=0, column=2, sticky="we", padx=sp(2))
        make_button(
            log_btns, "插牌", self._log_insert, font=self._font_btn,
            padx=sp(4), pady=sp(4),
        ).grid(row=0, column=3, sticky="we", padx=(sp(2), 0))
        row += 1

        # 开发按钮（采集训练素材/录屏）暂时隐藏：功能保留（F8/F9 快捷键仍生效）
        self.sample_btn = None
        self.rec_btn = None

        # ---- 收起/展开记牌器 ----
        self.toggle_btn = make_button(
            self.win, "◀ 收起记牌器", self._toggle_dashboard,
            font=self._font_btn, padx=sp(6), pady=sp(5),
        )
        self.toggle_btn.grid(row=row, column=0, columnspan=3, sticky="we",
                             padx=sp(8), pady=(0, sp(8)))
        row += 1
        # 收起时的紧凑总出牌行（默认隐藏）
        self._compact_grid_row = row
        self.compact_frame = tk.Frame(self.win, bg=BG_HEADER)
        self.compact_var = tk.StringVar()
        tk.Label(self.compact_frame, textvariable=self.compact_var,
                 font=self._font_sec, bg=BG_HEADER, fg=TEXT_GOLD,
                 anchor="w").pack(side="left", padx=sp(8), pady=sp(5))

    # ---- 收起/展开 ----
    def _toggle_dashboard(self):
        self._dashboard_collapsed = not self._dashboard_collapsed
        if self._dashboard_collapsed:
            self.dashboard.win.grid_remove()
            self.compact_frame.grid(row=self._compact_grid_row, column=0,
                                    columnspan=3, sticky="we")
            self.toggle_btn.config(text="▶ 展开记牌器")
            self._refresh_compact(self.state.players)
        else:
            self.compact_frame.grid_remove()
            self.dashboard.win.grid()
            self.toggle_btn.config(text="◀ 收起记牌器")
        if self.on_layout_change:
            self.on_layout_change(self._dashboard_collapsed)

    def _refresh_compact(self, players):
        """收起时底部紧凑行：5 个对手的总出牌数。"""
        by = {p.label: p for p in players}
        parts = [f"{lab} {by[lab].total_played}" for lab in self._opponent_labels]
        self.compact_var.set("    ".join(parts))


    # ---- 出牌日志操作 ----
    def _selected_uid(self):
        """当前选中的日志记录 uid（Treeview iid = uid 字符串）。"""
        if self.rule_engine is None:
            return None
        sel = self.log_list.selection()
        if not sel:
            return None
        try:
            return int(sel[0])
        except (ValueError, TypeError):
            return None

    def _log_confirm(self):
        uid = self._selected_uid()
        if uid is None:
            messagebox.showinfo("出牌日志", "请先在日志中选中一条记录。")
            return
        try:
            ev = self.rule_engine.confirm_record(uid)
            print(f"[日志] {ev}")
        except Exception as e:
            messagebox.showerror("确认失败", str(e))

    def _log_fix(self):
        uid = self._selected_uid()
        if uid is None:
            messagebox.showinfo("出牌日志", "请先在日志中选中一条记录。")
            return
        rec = self.rule_engine.log.get(uid)
        CardPickerDialog(
            self.win, f"修改 {rec['player']} 的出牌",
            row_order=self.state.config.row_order,
            initial=dict(rec["cards"]), need_player=False,
            on_done=lambda cards: self._apply_fix(uid, cards))

    def _apply_fix(self, uid, cards):
        try:
            ev = self.rule_engine.fix_record(uid, cards)
            print(f"[日志] {ev}")
        except Exception as e:
            messagebox.showerror("修改失败", str(e))

    def _log_delete(self):
        uid = self._selected_uid()
        if uid is None:
            messagebox.showinfo("出牌日志", "请先在日志中选中一条记录。")
            return
        rec = self.rule_engine.log.get(uid)
        if not messagebox.askyesno("删除记录", f"删除 {rec['player']} "
                                   f"{rec['cards']} 这条出牌？"):
            return
        try:
            ev = self.rule_engine.delete_record(uid)
            print(f"[日志] {ev}")
        except Exception as e:
            messagebox.showerror("删除失败", str(e))

    def _log_insert(self):
        uid = self._selected_uid()   # 可为 None（追加到末尾）
        CardPickerDialog(
            self.win, "插入漏掉的一手（到选中记录之前）",
            row_order=self.state.config.row_order,
            initial={}, need_player=True, labels=self.state.labels,
            on_done=lambda cards, player: self._apply_insert(player, cards, uid))

    def _apply_insert(self, player, cards, before_uid):
        try:
            ev = self.rule_engine.insert_record(player, cards,
                                                before_uid=before_uid)
            print(f"[日志] {ev}")
        except Exception as e:
            messagebox.showerror("插入失败", str(e))

    def refresh_log(self):
        """重建日志列表：座位图标 + 牌组，标红行红字；标题带待裁决计数。"""
        re = self.rule_engine
        try:
            for item in self.log_list.get_children():
                self.log_list.delete(item)
        except Exception:
            pass
        if re is None:
            return
        try:
            pending = sum(1 for r in re.log.records
                          if r["status"] == STATUS_FLAGGED)
            self.log_title_var.set(
                f"出牌日志（第{re.round_no}轮·第{re.hand_no}手"
                + (f"，⛔待裁决 {pending}" if pending else "")
                + "，选中后操作）")
            display = self.state.config.display_names
            last_iid = None
            for rec in re.log.records:
                if rec["kind"] == "clear":
                    continue   # 回收记录不显示（无裁决价值）
                idx = self._zebra ^ 1
                self._zebra = idx
                zebra = "z0" if idx == 0 else "z1"
                text = "  ".join(f"{display.get(k, k)}×{v}"
                                 for k, v in rec["cards"].items())
                icon = seat_icons.get(rec["player"])
                tags = (zebra, "flagged") if rec["status"] == STATUS_FLAGGED else (zebra,)
                iid = str(rec["uid"])
                self.log_list.insert(
                    "", "end", iid=iid, text=text, image=icon, tags=tags)
                last_iid = iid
            if last_iid is not None:
                self.log_list.see(last_iid)
        except Exception as e:
            print(f"[日志面板] 刷新异常: {e}")

    def _open_transfer(self) -> None:
        TransferDialog(self.win, self.state)

    def _lock(self) -> None:
        try:
            if self.lock_handler:
                self.lock_handler()  # 视觉校准为异步：后台抓屏，完成后由回调弹窗
            else:
                msg = self.state.lock_start()
                messagebox.showinfo("锁定开局", msg or "已进入正式出牌阶段。")
        except Exception as e:
            messagebox.showerror("锁定失败", str(e))

    def _reset(self) -> None:
        self.state.reset()
        if self.reset_handler:
            self.reset_handler()
        messagebox.showinfo("重置", "已重置 6 人牌局，等待新一轮买3/进贡。")

    def _capture_sample(self) -> None:
        if not self.sample_handler:
            return
        if self._sampling:
            return
        self._sampling = True
        print("[训练素材] 正在采集当前出牌池…")
        btn = getattr(self, "sample_btn", None)
        if btn is not None:
            btn.config(state="disabled")
        threading.Thread(target=self._capture_sample_work, daemon=True).start()

    def _capture_sample_work(self) -> None:
        result = None
        error = None
        try:
            result = self.sample_handler()
        except Exception as e:
            error = e

        def done():
            self._sampling = False
            btn = getattr(self, "sample_btn", None)
            if btn is not None:
                btn.config(state="normal")
            if error is not None:
                messagebox.showerror("训练素材采集失败", str(error))
            else:
                self.show_sample_notes(result)

        try:
            self.win.after(0, done)
        except tk.TclError:
            pass

    def _toggle_record(self) -> None:
        if not self.recorder:
            return
        path = self.recorder.toggle()
        self._update_record_btn()
        if path:
            messagebox.showinfo("录屏", f"已保存：{path}\n可用 python scripts/replay.py 回测。")

    def _update_record_btn(self) -> None:
        if not self.recorder:
            return
        btn = getattr(self, "rec_btn", None)
        if btn is None:
            return
        btn.config(text="停止录屏（F9）" if self.recorder.recording else "开始录屏（F9）")

    def show_lock_notes(self, notes) -> None:
        """锁定开局结果：主线程已打印到控制台/日志，这里仅保留接口。"""
        pass

    def show_occluded(self, occluded: bool, names: str = "") -> None:
        """显示/隐藏“游戏窗口被遮挡”提示（遮挡期间识别暂停）。"""
        try:
            if occluded:
                self.occluded_var.set(
                    "⛔ 游戏窗口被遮挡，识别已暂停" + (f"（{names}）" if names else ""))
                self.occluded_lbl.grid(row=0, column=0, columnspan=3, sticky="w",
                                       padx=sp(6), pady=(sp(4), 0))
            else:
                self.occluded_var.set("")
                self.occluded_lbl.grid_remove()
        except Exception as e:
            print(f"[UI] 遮挡提示失败: {e}")

    def show_sample_notes(self, result) -> None:
        """训练素材采集结果：打印到控制台/日志。"""
        path = result.get("dir", "")
        count = result.get("count", 0)
        print(f"[训练素材] 已保存 {count} 个出牌池 PNG -> {path}")

    def refresh_rule_status(self) -> None:
        """规则层变化 → 刷新出牌日志列表与待裁决计数（标题行）。"""
        self.refresh_log()


class TransferDialog:
    """通用手动转移对话框：买3/买4/进贡 都通过它录入。"""

    def __init__(self, master: tk.Misc, state, on_done=None):
        self.state = state
        self.on_done = on_done
        labels = state.labels
        display = state.config.display_names
        card_values = [display.get(k, k) for k in state.config.row_order]

        self.win = tk.Toplevel(master)
        self.win.title("手动转移")
        self.win.attributes("-topmost", True)

        ttk.Label(self.win, text="从（卖出/进贡方）").grid(row=0, column=0, padx=sp(6), pady=sp(4), sticky="w")
        self.src_cb = ttk.Combobox(self.win, values=labels, width=8, state="readonly")
        self.src_cb.current(0)
        self.src_cb.grid(row=0, column=1, padx=sp(6), pady=sp(4))

        ttk.Label(self.win, text="到（买入/收贡方）").grid(row=1, column=0, padx=sp(6), pady=sp(4), sticky="w")
        self.dst_cb = ttk.Combobox(self.win, values=labels, width=8, state="readonly")
        self.dst_cb.current(1 if len(labels) > 1 else 0)
        self.dst_cb.grid(row=1, column=1, padx=sp(6), pady=sp(4))

        ttk.Label(self.win, text="牌型").grid(row=2, column=0, padx=sp(6), pady=sp(4), sticky="w")
        self.card_cb = ttk.Combobox(self.win, values=card_values, width=10, state="readonly")
        self.card_cb.current(0)
        self.card_cb.grid(row=2, column=1, padx=sp(6), pady=sp(4))

        ttk.Label(self.win, text="数量").grid(row=3, column=0, padx=sp(6), pady=sp(4), sticky="w")
        self.count_sp = ttk.Spinbox(self.win, from_=1, to=10, width=4)
        self.count_sp.set(1)
        self.count_sp.grid(row=3, column=1, padx=sp(6), pady=sp(4))

        ttk.Button(self.win, text="确定", command=self._apply).grid(
            row=4, column=0, columnspan=2, sticky="we", padx=sp(6), pady=sp(6))

    def _apply(self) -> None:
        try:
            key = self.card_cb.get()
            count = int(self.count_sp.get())
            self.state.transfer(self.src_cb.get(), self.dst_cb.get(), {key: count})
            if self.on_done:
                self.on_done()
            self.win.destroy()
        except Exception as e:
            messagebox.showerror("转移失败", str(e))


class CardPickerDialog:
    """牌组快速选择器：修改/插入日志记录用（点击牌点 ± 张数，右键减）。

    on_done 回调：need_player=False 时 on_done(cards)；True 时 on_done(cards, player)。
    """

    def __init__(self, master, title, row_order, initial=None,
                 need_player=False, labels=None, on_done=None):
        self.row_order = row_order
        self.need_player = need_player
        self.on_done = on_done
        self.counts = Counter(initial or {})
        self.player = None
        self.win = tk.Toplevel(master)
        self.win.title(title)
        self.win.attributes("-topmost", True)

        row = 0
        if need_player:
            ttk.Label(self.win, text="谁出的牌").grid(
                row=row, column=0, padx=sp(6), pady=sp(4), sticky="w")
            self._seat_btns = {}
            seat_frame = tk.Frame(self.win)
            seat_frame.grid(row=row, column=1, padx=sp(6), pady=sp(4), sticky="w")
            # 只保留 5 个对手位，固定顺序：上联、上家、下家、下联、对门
            order = ["上联邦", "上家", "下家", "下联邦", "对门"]
            seat_labels = [l for l in order if l in (labels or [])]
            self.player = seat_labels[0] if seat_labels else None
            for lab in seat_labels:
                b = tk.Button(seat_frame, image=seat_icons.get(lab),
                              command=lambda l=lab: self._pick_seat(l),
                              relief="flat", bd=2)
                b.pack(side="left", padx=sp(2))
                self._seat_btns[lab] = b
            self._pick_seat(self.player)
            row += 1

        ttk.Label(self.win, text="点牌点加张（右键减）").grid(
            row=row, column=0, padx=sp(6), pady=sp(4), sticky="w")
        card_frame = tk.Frame(self.win)
        card_frame.grid(row=row, column=1, padx=sp(6), pady=sp(4), sticky="w")
        self._card_btns = {}
        for i, key in enumerate(row_order):
            b = tk.Button(card_frame, width=5, command=lambda k=key: self._add(k))
            b.grid(row=i // 5, column=i % 5, padx=sp(2), pady=sp(2))
            b.bind("<Button-3>", lambda e, k=key: self._sub(k))
            self._card_btns[key] = b
        row += 1

        self.preview_var = tk.StringVar()
        ttk.Label(self.win, textvariable=self.preview_var,
                  font=("Microsoft YaHei UI", fsize(10), "bold")).grid(
            row=row, column=0, columnspan=2, padx=sp(6), pady=sp(4))
        row += 1

        btn_row = tk.Frame(self.win)
        btn_row.grid(row=row, column=0, columnspan=2, sticky="we",
                     padx=sp(6), pady=sp(6))
        ttk.Button(btn_row, text="清空", command=self._clear).pack(
            side="left", padx=sp(4))
        ttk.Button(btn_row, text="确定", command=self._apply).pack(
            side="left", padx=sp(4))
        self.win.bind("<Return>", lambda e: self._apply())
        self.win.bind("<Escape>", lambda e: self.win.destroy())
        self._refresh()

    def _pick_seat(self, lab):
        self.player = lab
        for l, b in self._seat_btns.items():
            b.config(relief="sunken" if l == lab else "flat", bd=2)

    def _add(self, key):
        self.counts[key] += 1
        self._refresh()

    def _sub(self, key):
        if self.counts.get(key, 0) > 0:
            self.counts[key] -= 1
            if self.counts[key] == 0:
                del self.counts[key]
            self._refresh()

    def _clear(self):
        self.counts.clear()
        self._refresh()

    def _refresh(self):
        for key, b in self._card_btns.items():
            n = self.counts.get(key, 0)
            b.config(text=f"{key}×{n}" if n else key,
                     relief="raised" if n else "flat")
        if self.counts:
            self.preview_var.set(
                "  ".join(f"{k}×{v}" for k, v in self.counts.items()))
        else:
            self.preview_var.set("（未选牌）")

    def _apply(self):
        cards = dict(self.counts)
        if not cards:
            return   # 空选择不提交
        try:
            if self.need_player:
                self.on_done(cards, self.player)
            else:
                self.on_done(cards)
            self.win.destroy()
        except Exception as e:
            messagebox.showerror("选择失败", str(e))
