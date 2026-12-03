"""卡密激活弹窗（复用 app/ui_theme.py 暗色主题）。"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from typing import TYPE_CHECKING

from ..paths import APP_NAME, APP_VERSION
from ..ui_theme import (
    BG_APP, BG_PANEL, BG_SEAT, BG_TOPBAR, BORDER_GOLD, BORDER_SEAT,
    BTN_DISABLED_BG, BTN_DISABLED_FG, BTN_PLUS_BG, BTN_PLUS_HOVER,
    BTN_RESET_BG, BTN_RESET_HOVER, FG_LEFT_PILL, FG_OCCLUDED,
    FG_SEAT_NAME, FG_STATUS, build_custom_titlebar, make_button,
)

if TYPE_CHECKING:
    from . import LicenseManager


def show_activation_dialog(root: tk.Tk, manager: "LicenseManager", initial_message: str = "") -> bool:
    """弹出模态卡密激活窗口，返回是否激活成功。"""
    result = [False]
    busy = [False]

    dlg = tk.Toplevel(root)
    dlg.title(f"{APP_NAME} · 授权激活")
    dlg.configure(bg=BG_APP)
    dlg.resizable(False, False)

    def _on_cancel(_event=None):
        result[0] = False
        dlg.destroy()

    outer = tk.Frame(dlg, bg=BG_PANEL, highlightbackground=BORDER_GOLD, highlightthickness=1)
    outer.pack(fill="both", expand=True)

    build_custom_titlebar(
        dlg,
        outer,
        f"{APP_NAME} · 授权激活",
        on_close=_on_cancel,
        minimizable=False,
        show_in_taskbar=False,
    )

    body = tk.Frame(outer, bg=BG_PANEL)
    body.pack(fill="both", expand=True, padx=16, pady=(12, 14))

    tk.Label(
        body,
        text=f"{APP_NAME} v{APP_VERSION}",
        bg=BG_PANEL,
        fg=FG_SEAT_NAME,
        font=("Microsoft YaHei UI", 11, "bold"),
    ).pack(anchor="w", pady=(0, 3))

    tk.Label(
        body,
        text="请输入卡密完成激活（一机一码）",
        bg=BG_PANEL,
        fg=FG_STATUS,
        font=("Microsoft YaHei UI", 9),
    ).pack(anchor="w", pady=(0, 10))

    # 机器码展示行 + 一键复制
    hwid_row = tk.Frame(body, bg=BG_SEAT, highlightbackground=BORDER_SEAT, highlightthickness=1)
    hwid_row.pack(fill="x", pady=(0, 10))

    tk.Label(
        hwid_row,
        text=f"机器码：{manager.hwid}",
        bg=BG_SEAT,
        fg=FG_LEFT_PILL,
        font=("Consolas", 9),
    ).pack(side="left", padx=8, pady=6)

    def _copy_hwid():
        try:
            dlg.clipboard_clear()
            dlg.clipboard_append(manager.hwid)
            status_var.set("已复制机器码到剪贴板")
            status_lbl.configure(fg=FG_LEFT_PILL)
        except Exception:
            pass

    make_button(
        hwid_row,
        "复制",
        _copy_hwid,
        font=("Microsoft YaHei UI", 8),
        bg=BG_TOPBAR,
        hover_bg="#244a3a",
        fg="#e2f5ec",
        padx=10,
        pady=2,
    ).pack(side="right", padx=6, pady=4)

    # 卡密输入框
    key_var = tk.StringVar()
    entry = tk.Entry(
        body,
        textvariable=key_var,
        width=40,
        bg=BG_SEAT,
        fg="#ffffff",
        insertbackground="#ffffff",
        relief="flat",
        highlightbackground=BORDER_SEAT,
        highlightcolor=BORDER_GOLD,
        highlightthickness=1,
        font=("Consolas", 10),
    )
    entry.pack(fill="x", pady=(0, 8), ipady=6)
    entry.focus_set()

    init_msg = initial_message or ""
    init_fg = FG_LEFT_PILL if init_msg.startswith("当前授权") else FG_OCCLUDED
    status_var = tk.StringVar(value=init_msg)
    status_lbl = tk.Label(
        body,
        textvariable=status_var,
        bg=BG_PANEL,
        fg=init_fg,
        font=("Microsoft YaHei UI", 9),
        wraplength=340,
        justify="left",
    )
    status_lbl.pack(anchor="w", pady=(0, 10))

    btn_row = tk.Frame(body, bg=BG_PANEL)
    btn_row.pack(fill="x")

    def _set_busy(flag: bool):
        busy[0] = flag
        if flag:
            act_btn.configure(state="disabled", text="正在校验…", bg=BTN_DISABLED_BG, fg=BTN_DISABLED_FG)
        else:
            act_btn.configure(state="normal", text="激活授权", bg=BTN_PLUS_BG, fg="#ffffff")

    def _on_activate(_event=None):
        if busy[0]:
            return
        key = key_var.get().strip()
        if not key:
            status_var.set("请先输入卡密")
            status_lbl.configure(fg=FG_OCCLUDED)
            return
        _set_busy(True)
        status_var.set("正在连接授权服务器…")
        status_lbl.configure(fg=FG_STATUS)

        res_q: "queue.Queue" = queue.Queue(maxsize=1)

        def _worker():
            info = manager.activate(key)
            res_q.put(info)

        def _poll_result():
            if not dlg.winfo_exists():
                return
            try:
                info = res_q.get_nowait()
            except queue.Empty:
                dlg.after(50, _poll_result)
                return
            _set_busy(False)
            if info.is_active:
                result[0] = True
                dlg.destroy()
            else:
                status_var.set(info.message or "激活失败，请检查卡密")
                status_lbl.configure(fg=FG_OCCLUDED)

        threading.Thread(target=_worker, daemon=True, name="license-activate").start()
        dlg.after(50, _poll_result)

    act_btn = make_button(
        btn_row,
        "激活授权",
        _on_activate,
        font=("Microsoft YaHei UI", 9, "bold"),
        bg=BTN_PLUS_BG,
        hover_bg=BTN_PLUS_HOVER,
        fg="#ffffff",
        padx=14,
        pady=5,
    )
    act_btn.pack(side="right")

    cancel_text = "关闭" if manager.current_info.is_active else "退出"
    make_button(
        btn_row,
        cancel_text,
        _on_cancel,
        font=("Microsoft YaHei UI", 9),
        bg=BTN_RESET_BG,
        hover_bg=BTN_RESET_HOVER,
        fg="#ffffff",
        padx=14,
        pady=5,
    ).pack(side="right", padx=(0, 8))

    dlg.bind("<Return>", _on_activate)
    dlg.bind("<Escape>", _on_cancel)
    dlg.protocol("WM_DELETE_WINDOW", _on_cancel)

    # 居中显示
    dlg.update_idletasks()
    w, h = dlg.winfo_reqwidth(), dlg.winfo_reqheight()
    sw, sh = dlg.winfo_screenwidth(), dlg.winfo_screenheight()
    dlg.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 2}")

    dlg.grab_set()
    root.wait_window(dlg)
    return result[0]
