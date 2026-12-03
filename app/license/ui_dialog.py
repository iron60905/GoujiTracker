"""卡密激活弹窗（复用 app/ui_theme.py 暗色主题）。"""
from __future__ import annotations

import threading
import tkinter as tk
from typing import TYPE_CHECKING

from ..paths import APP_NAME, APP_VERSION
from ..ui_theme import (
    BG_APP, BG_PANEL, BG_SEAT, BG_TOPBAR, BORDER_GOLD, BORDER_SEAT,
    BTN_DISABLED_BG, BTN_DISABLED_FG, BTN_PLUS_BG, BTN_RESET_BG,
    FG_LEFT_PILL, FG_OCCLUDED, FG_SEAT_NAME, FG_STATUS, enable_dark_titlebar,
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
    enable_dark_titlebar(dlg)

    outer = tk.Frame(dlg, bg=BG_PANEL, highlightbackground=BORDER_GOLD, highlightthickness=1)
    outer.pack(fill="both", expand=True, padx=12, pady=12)

    tk.Label(
        outer,
        text=f"{APP_NAME} v{APP_VERSION}",
        bg=BG_PANEL,
        fg=FG_SEAT_NAME,
        font=("Microsoft YaHei UI", 12, "bold"),
    ).pack(anchor="w", padx=16, pady=(14, 4))

    tk.Label(
        outer,
        text="请输入卡密完成激活（一机一码）",
        bg=BG_PANEL,
        fg=FG_STATUS,
        font=("Microsoft YaHei UI", 9),
    ).pack(anchor="w", padx=16, pady=(0, 10))

    # 机器码展示行 + 一键复制
    hwid_row = tk.Frame(outer, bg=BG_SEAT, highlightbackground=BORDER_SEAT, highlightthickness=1)
    hwid_row.pack(fill="x", padx=16, pady=(0, 10))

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

    tk.Button(
        hwid_row,
        text="复制",
        command=_copy_hwid,
        bg=BG_TOPBAR,
        fg="#ffffff",
        activebackground=BG_PANEL,
        activeforeground="#ffffff",
        relief="flat",
        padx=8,
        pady=2,
        cursor="hand2",
    ).pack(side="right", padx=6, pady=4)

    # 卡密输入框
    key_var = tk.StringVar()
    entry = tk.Entry(
        outer,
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
    entry.pack(fill="x", padx=16, pady=(0, 8), ipady=6)
    entry.focus_set()

    status_var = tk.StringVar(value=initial_message or "")
    status_lbl = tk.Label(
        outer,
        textvariable=status_var,
        bg=BG_PANEL,
        fg=FG_OCCLUDED,
        font=("Microsoft YaHei UI", 9),
        wraplength=340,
        justify="left",
    )
    status_lbl.pack(anchor="w", padx=16, pady=(0, 10))

    btn_row = tk.Frame(outer, bg=BG_PANEL)
    btn_row.pack(fill="x", padx=16, pady=(0, 14))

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

        def _worker():
            info = manager.activate(key)

            def _finish():
                if not dlg.winfo_exists():
                    return
                _set_busy(False)
                if info.is_active:
                    result[0] = True
                    dlg.destroy()
                else:
                    status_var.set(info.message or "激活失败，请检查卡密")
                    status_lbl.configure(fg=FG_OCCLUDED)

            dlg.after(0, _finish)

        threading.Thread(target=_worker, daemon=True, name="license-activate").start()

    def _on_cancel():
        result[0] = False
        dlg.destroy()

    act_btn = tk.Button(
        btn_row,
        text="激活授权",
        command=_on_activate,
        bg=BTN_PLUS_BG,
        fg="#ffffff",
        relief="flat",
        padx=14,
        pady=5,
        cursor="hand2",
    )
    act_btn.pack(side="right")

    tk.Button(
        btn_row,
        text="退出",
        command=_on_cancel,
        bg=BTN_RESET_BG,
        fg="#ffffff",
        relief="flat",
        padx=14,
        pady=5,
        cursor="hand2",
    ).pack(side="right", padx=(0, 8))

    dlg.bind("<Return>", _on_activate)
    dlg.protocol("WM_DELETE_WINDOW", _on_cancel)

    # 居中显示
    dlg.update_idletasks()
    w, h = dlg.winfo_reqwidth(), dlg.winfo_reqheight()
    sw, sh = dlg.winfo_screenwidth(), dlg.winfo_screenheight()
    dlg.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 2}")

    dlg.grab_set()
    root.wait_window(dlg)
    return result[0]
