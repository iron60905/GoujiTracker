"""交互式牌角模板构建器 + ROI 标定工具。

因为牌面风格需要人工确认，本工具让主播用眼睛完成标定：
  1. 打开一张游戏截图
  2. 框选"手牌区"（红色框）
  3. 自动检测手牌里的所有牌角，逐个标注牌型（大/小/2/帽/凯/圈/勾/十/鹰/8…）
  4. 依次框选 6 个出牌池（绿色框），顺序对应 player_labels
  5. 保存：模板 PNG -> templates/，ROI -> config.json

运行：python scripts/template_builder.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import base64
import json
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from app.config import ConfigManager
from app.recognizer import glyph_blobs, tight_crop

# (显示标签, 底层牌型主键)
LABEL_MAP = [
    ("鹰", "鹰"), ("大王", "大王"), ("小王", "小王"), ("2", "2"), ("A", "A"), ("K", "K"),
    ("Q", "Q"), ("J", "J"), ("10", "10"), ("9", "9"), ("8", "8"),
    ("7", "7"), ("6", "6"), ("5", "5"), ("4", "4"), ("3", "3"),
]
LABEL_VALUES = [t[0] for t in LABEL_MAP]
LABEL_TO_KEY = dict(LABEL_MAP)

MODE_HAND = "画手牌区"
MODE_POOL_PREFIX = "画出牌池: "
MODE_ADD_CORNER = "框选牌角(加模板)"
from app.paths import TEMPLATE_DIR


class TemplateBuilder:
    def __init__(self, root: tk.Tk, cfg: ConfigManager):
        self.root = root
        self.cfg = cfg
        root.title("记牌器 - 模板标定工具")

        self.full = None            # 全分辨率 BGR 图
        self.scale = 1.0
        self.zoom = 1.0             # 1.0 = 适应窗口
        self._img_disp_w = 0
        self._img_disp_h = 0
        self.photo = None
        self._photo_refs = []

        self.hand_rect = None       # (x0,y0,x1,y1) 全分辨率
        self.pool_rects = {}        # label -> (x0,y0,x1,y1) 全分辨率
        self.corners = []           # [(crop_bgr, full_rect), ...]
        self.corner_widgets = []    # 右侧列表的控件引用
        self.corner_labels = []     # 每个牌角对应的牌型 StringVar（重建列表时保留）

        self._drag_start = None     # 画框用（画布坐标）
        self._mode = tk.StringVar(value=MODE_HAND)

        self._build_ui()
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

    # ---------- UI ----------
    def _build_ui(self):
        self.topbar = ttk.Frame(self.root)
        self.topbar.pack(fill="x", padx=6, pady=4)
        ttk.Button(self.topbar, text="打开截图", command=self.open_image).pack(side="left")
        ttk.Button(self.topbar, text="自动框选手牌区", command=self.auto_hand_rect).pack(side="left", padx=(8, 0))
        ttk.Button(self.topbar, text="保存模板+ROI", command=self.save_all).pack(side="left", padx=(8, 0))
        ttk.Button(self.topbar, text="放大", command=lambda: self._set_zoom(self.zoom * 1.4)).pack(side="left", padx=(12, 0))
        ttk.Button(self.topbar, text="缩小", command=lambda: self._set_zoom(self.zoom / 1.4)).pack(side="left", padx=(4, 0))
        ttk.Button(self.topbar, text="适应窗口", command=lambda: self._set_zoom(1.0)).pack(side="left", padx=(4, 0))
        self.mode_cb = ttk.Combobox(
            self.topbar,
            values=[MODE_HAND, MODE_ADD_CORNER]
            + [MODE_POOL_PREFIX + lbl for lbl in self.cfg.player_labels],
            state="readonly", width=16)
        self.mode_cb.set(MODE_HAND)
        self.mode_cb.bind("<<ComboboxSelected>>", lambda e: self._set_mode())
        self.mode_cb.pack(side="left", padx=(12, 0))
        self.file_lbl = ttk.Label(self.topbar, text="未加载图片", foreground="#666")
        self.file_lbl.pack(side="left", padx=(12, 0))
        ttk.Button(self.topbar, text="清空", command=self.clear_all).pack(side="right")

        main = ttk.PanedWindow(self.root, orient="horizontal")
        main.pack(fill="both", expand=True, padx=6, pady=4)

        # 左侧：截图画布
        left = ttk.Frame(main)
        main.add(left, weight=3)
        self.canvas = tk.Canvas(left, bg="#222", highlightthickness=0)
        vsb = ttk.Scrollbar(left, orient="vertical", command=self.canvas.yview)
        hsb = ttk.Scrollbar(left, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        # 右侧：标注列表
        right = ttk.Frame(main)
        main.add(right, weight=1)
        ttk.Label(right, text="使用说明：", font=("Microsoft YaHei UI", 9, "bold")).pack(anchor="w", padx=4, pady=(2, 0))
        for line in [
            "1. 打开一张手牌截图",
            "2. 点【自动框选手牌区】或手动框住两排手牌",
            "3. 滚轮可放大缩小；框牌角时放大到看清数字",
            "4. 模式切到【框选牌角】，放大后按住拖动圈住角牌上的【数字/汉字】，松手自动收紧裁切",
            "5. 框要套住字的整体，别留太多空隙；裁歪了就点【删】重来",
            "6. 框完一个，在右侧给它选牌型；同一个牌型不用重复框",
            "7. 模式切到【画出牌池: XXX】，依次框 5 个对手的出牌池（己的不用框）",
            "8. 保存模板+ROI",
        ]:
            ttk.Label(right, text=line, foreground="#666").pack(anchor="w", padx=4)
        ttk.Label(right, text="牌角标注（选牌型，没标则跳过）").pack(anchor="w", padx=4, pady=(4, 2))
        self._list_canvas = tk.Canvas(right, highlightthickness=0)
        list_vsb = ttk.Scrollbar(right, orient="vertical", command=self._list_canvas.yview)
        self.crop_frame = ttk.Frame(self._list_canvas)
        self.crop_frame.bind("<Configure>", lambda e: self._list_canvas.configure(scrollregion=self._list_canvas.bbox("all")))
        self._list_canvas.create_window((0, 0), window=self.crop_frame, anchor="nw")
        self._list_canvas.configure(yscrollcommand=list_vsb.set)
        self._list_canvas.pack(side="left", fill="both", expand=True)
        list_vsb.pack(side="right", fill="y")

    def _set_mode(self):
        pass

    # ---------- 图像与画布 ----------
    def open_image(self):
        path = filedialog.askopenfilename(
            title="选择游戏截图",
            filetypes=[("图片", "*.png *.jpg *.jpeg *.bmp"), ("所有文件", "*.*")])
        if not path:
            return
        self.full = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.hand_rect = None
        self.pool_rects = {}
        self.corners = []
        self.corner_labels = []
        self._load_existing_roi()
        self._show_image()
        self.file_lbl.config(text=os.path.basename(path))

    def _load_existing_roi(self):
        """把 config.json 里已保存的 ROI 重新加载到画布，避免重开工具后被清空。"""
        roi = self.cfg.data.get("roi", {}) or {}
        hr = roi.get("hand_region_self")
        if hr and hr.get("w") and hr.get("h"):
            self.hand_rect = (hr["x"], hr["y"], hr["x"] + hr["w"], hr["y"] + hr["h"])
        pools = roi.get("played_pools") or {}
        for label in self.cfg.player_labels:
            r = pools.get(label)
            if r:
                self.pool_rects[label] = (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"])

    def _show_image(self):
        if self.full is None:
            return
        self._render_image()
        # 首帧布局完成后再适配一次，确保按真实面板尺寸
        self.root.after(60, self._render_image)

    def _fit_scale(self):
        H, W = self.full.shape[:2]
        vw = max(self.canvas.winfo_width(), 300)
        vh = max(self.canvas.winfo_height(), 200)
        return min(vw / W, vh / H)

    def _render_image(self):
        if self.full is None:
            return
        H, W = self.full.shape[:2]
        self.scale = self._fit_scale() * self.zoom
        sw = max(1, int(W * self.scale))
        sh = max(1, int(H * self.scale))
        self._img_disp_w, self._img_disp_h = sw, sh
        small = cv2.resize(self.full, (sw, sh))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        ok, buf = cv2.imencode(".png", rgb)
        self.photo = tk.PhotoImage(data=base64.b64encode(buf.tobytes()))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw", tags="img")
        self.canvas.config(scrollregion=(0, 0, sw, sh))
        self._render_rects()

    def _on_canvas_resize(self, _e):
        # 仅在适应窗口(zoom=1)时跟随重排，缩放中不打断
        if self.full is not None and abs(self.zoom - 1.0) < 1e-6:
            self._render_image()

    def _set_zoom(self, zoom):
        zoom = min(max(zoom, 0.5), 6.0)
        ix, iy = self._view_center_image()
        self.zoom = zoom
        self._render_image()
        self._set_view_center(ix, iy)

    def _on_wheel(self, e):
        if self.full is None:
            return
        factor = 1.25 if e.delta > 0 else 0.8
        self._set_zoom(self.zoom * factor)

    def _view_center_image(self):
        """当前视口中心对应的全分辨率图像坐标。"""
        vw = max(self.canvas.winfo_width(), 1)
        vh = max(self.canvas.winfo_height(), 1)
        tw = max(self._img_disp_w, vw)
        th = max(self._img_disp_h, vh)
        ox = self.canvas.xview()[0] * tw
        oy = self.canvas.yview()[0] * th
        return (ox + vw / 2) / self.scale, (oy + vh / 2) / self.scale

    def _set_view_center(self, ix, iy):
        vw = max(self.canvas.winfo_width(), 1)
        vh = max(self.canvas.winfo_height(), 1)
        tw = max(self._img_disp_w, vw)
        th = max(self._img_disp_h, vh)
        if tw > vw:
            fx = min(max((ix * self.scale - vw / 2) / (tw - vw), 0.0), 1.0)
            self.canvas.xview_moveto(fx)
        if th > vh:
            fy = min(max((iy * self.scale - vh / 2) / (th - vh), 0.0), 1.0)
            self.canvas.yview_moveto(fy)

    def _to_full(self, cx, cy):
        return int(cx / self.scale), int(cy / self.scale)

    def _render_rects(self):
        self.canvas.delete("roi")
        if self.hand_rect:
            x0, y0, x1, y1 = [int(v * self.scale) for v in self.hand_rect]
            self.canvas.create_rectangle(x0, y0, x1, y1, outline="#ff4444", width=2, tags="roi")
            self.canvas.create_text(x0 + 2, y0 + 2, text="手牌", anchor="nw", fill="#ff4444", tags="roi")
        for label, r in self.pool_rects.items():
            x0, y0, x1, y1 = [int(v * self.scale) for v in r]
            self.canvas.create_rectangle(x0, y0, x1, y1, outline="#44ff44", width=2, tags="roi")
            self.canvas.create_text(x0 + 2, y0 + 2, text=label, anchor="nw", fill="#44ff44", tags="roi")
        for crop, (rx0, ry0, rx1, ry1) in self.corners:
            self.canvas.create_rectangle(int(rx0 * self.scale), int(ry0 * self.scale),
                                         int(rx1 * self.scale), int(ry1 * self.scale),
                                         outline="#44aaff", width=1, tags="roi")

    # ---------- 画框交互（坐标一律转画布坐标） ----------
    def _on_press(self, e):
        self._drag_start = (self.canvas.canvasx(e.x), self.canvas.canvasy(e.y))

    def _on_drag(self, e):
        if not self._drag_start:
            return
        self.canvas.delete("drag")
        x0, y0 = self._drag_start
        cx, cy = self.canvas.canvasx(e.x), self.canvas.canvasy(e.y)
        self.canvas.create_rectangle(x0, y0, cx, cy, outline="#ffaa00", width=1, tags="drag")

    def _on_release(self, e):
        if not self._drag_start:
            return
        sx, sy = self._drag_start
        ex, ey = self.canvas.canvasx(e.x), self.canvas.canvasy(e.y)
        moved = abs(ex - sx) + abs(ey - sy)
        mode = self.mode_cb.get()
        if mode == MODE_ADD_CORNER:
            if moved < 8:
                # 单击：以点击处为中心取一个 24×24 的小框
                fx, fy = self._to_full(ex, ey)
                self._add_corner_box(fx - 12, fy - 12, fx + 12, fy + 12)
            else:
                # 拖动：按用户画的框收紧裁切
                x0, y0 = self._to_full(min(sx, ex), min(sy, ey))
                x1, y1 = self._to_full(max(sx, ex), max(sy, ey))
                self._add_corner_box(x0, y0, x1, y1)
            self.canvas.delete("drag")
            self._drag_start = None
            return
        if moved < 8:
            self._drag_start = None
            return
        x0, y0 = self._to_full(min(sx, ex), min(sy, ey))
        x1, y1 = self._to_full(max(sx, ex), max(sy, ey))
        if mode == MODE_HAND:
            self.hand_rect = (x0, y0, x1, y1)
        else:
            label = mode[len(MODE_POOL_PREFIX):]
            self.pool_rects[label] = (x0, y0, x1, y1)
        self.canvas.delete("drag")
        self._render_rects()
        self._drag_start = None

    # ---------- 牌角检测 ----------

    def auto_hand_rect(self):
        """自动框选手牌区：找下半屏最宽的高亮行带（手牌两排）。"""
        if self.full is None:
            messagebox.showwarning("提示", "请先打开截图")
            return
        gray = cv2.cvtColor(self.full, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        bright = (gray > 170).astype(np.uint8)
        sub = bright[int(H * 0.5):, :]
        rowsum = sub.sum(axis=1)
        # 找高亮行带，间距小于 25 的行带合并（覆盖两排手牌及其间隔）
        bands = []
        y0 = None
        for i, v in enumerate(rowsum):
            if v > W * 0.2:
                if y0 is None:
                    y0 = i
            else:
                if y0 is not None:
                    if bands and y0 - bands[-1][1] < 25:
                        bands[-1] = (bands[-1][0], i)
                    else:
                        bands.append((y0, i))
                    y0 = None
        if y0 is not None:
            if bands and y0 - bands[-1][1] < 25:
                bands[-1] = (bands[-1][0], len(rowsum))
            else:
                bands.append((y0, len(rowsum)))
        if bands:
            best = max(bands, key=lambda b: b[1] - b[0])
            gy0, gy1 = int(H * 0.5) + best[0], int(H * 0.5) + best[1]
            colsum = bright[gy0:gy1, :].sum(axis=0)
            xs = np.where(colsum > (gy1 - gy0) * 0.3)[0]
            if len(xs) > 5:
                pad_x = int((int(xs.max()) - int(xs.min())) * 0.02)
                pad_y = int((gy1 - gy0) * 0.05)
                self.hand_rect = (max(0, int(xs.min()) - pad_x), max(0, gy0 - pad_y),
                                  min(W, int(xs.max()) + pad_x), min(H, gy1 + pad_y))
                self._render_rects()
                messagebox.showinfo("完成", "已自动框选手牌区，不准的话手动重框即可")
                return
        messagebox.showwarning("提示", "自动框选手牌区失败，请手动拖框")

    def _add_corner_box(self, x0, y0, x1, y1):
        """用户手动画框圈住角标，程序在框内自动吸附字形并紧致裁剪（与识别端一致）。"""
        H, W = self.full.shape[:2]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        if x1 - x0 < 10 or y1 - y0 < 10:
            return
        sub = self.full[y0:y1, x0:x1]
        blobs = glyph_blobs(sub)
        if blobs:
            best = max(blobs, key=lambda b: b[4])   # 框内最大的字形（牌角字比花色大）
            bx, by, bw, bh, _ = best
            pad = max(4, min(bw, bh) // 4)
            # 以整图为界裁剪，不被用户框裁掉余边，保证与识别端余边一致
            cx0 = max(0, x0 + bx - pad); cy0 = max(0, y0 + by - pad)
            cx1 = min(W, x0 + bx + bw + pad); cy1 = min(H, y0 + by + bh + pad)
            crop = self.full[cy0:cy1, cx0:cx1]
            rect = (cx0, cy0, cx1, cy1)
        else:
            crop = sub
            rect = (x0, y0, x1, y1)
        self.corners.append((crop, rect))
        self.corner_labels.append(tk.StringVar())
        self._render_rects()
        self._rebuild_crop_list()

    # ---------- 标注列表 ----------
    def _rebuild_crop_list(self):
        for fr, _var, _cb in self.corner_widgets:
            fr.destroy()
        self.corner_widgets = []
        for idx, (crop, rect) in enumerate(self.corners):
            fr = ttk.Frame(self.crop_frame)
            fr.pack(fill="x", padx=2, pady=2)
            img = self._cv_to_photo(crop, scale=4)
            ttk.Label(fr, image=img).pack(side="left")
            self._photo_refs.append(img)
            var = self.corner_labels[idx]   # 复用已有变量，保留已选牌型
            cb = ttk.Combobox(fr, textvariable=var, values=LABEL_VALUES, state="normal", width=6)
            cb.pack(side="left", padx=4)
            ttk.Button(fr, text="删", width=2,
                       command=lambda i=idx: self._del_corner(i)).pack(side="left")
            self.corner_widgets.append((fr, var, cb))

    def _cv_to_photo(self, bgr, scale=3):
        if bgr.size == 0:
            bgr = np.full((16, 16, 3), 200, np.uint8)
        img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ok, buf = cv2.imencode(".png", rgb)
        return tk.PhotoImage(data=base64.b64encode(buf.tobytes()))

    def _del_corner(self, idx):
        del self.corners[idx]
        del self.corner_labels[idx]
        self._render_rects()
        self._rebuild_crop_list()

    def clear_all(self):
        self.hand_rect = None
        self.pool_rects = {}
        self.corners = []
        self.corner_labels = []
        self._render_rects()
        self._rebuild_crop_list()

    # ---------- 保存 ----------
    def save_all(self):
        if not self.hand_rect:
            messagebox.showwarning("提示", "请先框选手牌区")
            return
        os.makedirs(TEMPLATE_DIR, exist_ok=True)
        # 读入旧索引：只覆盖本次重框的牌型，未重框的保留，避免部分保存清掉其他模板
        index = {}
        idx_path = os.path.join(TEMPLATE_DIR, "index.json")
        if os.path.exists(idx_path):
            try:
                index = json.load(open(idx_path, "r", encoding="utf-8"))
            except Exception:
                index = {}
        saved = 0
        for idx, (crop, rect) in enumerate(self.corners):
            label = self.corner_labels[idx].get().strip()
            if not label or label not in LABEL_TO_KEY:
                continue
            key = LABEL_TO_KEY[label]
            # 删除该牌型的旧模板文件，避免孤儿残留
            for old in index.pop(key, []):
                oldp = os.path.join(TEMPLATE_DIR, old)
                if os.path.exists(oldp):
                    os.remove(oldp)
            fname = f"{key}_{idx}.png"
            ok, buf = cv2.imencode(".png", crop)
            with open(os.path.join(TEMPLATE_DIR, fname), "wb") as f:
                f.write(buf.tobytes())
            index.setdefault(key, []).append(fname)
            saved += 1
        # 模板索引：紧跟模板写入，避免后续配置保存失败导致索引丢失
        with open(idx_path, "w", encoding="utf-8") as f:
            json.dump(index, f, ensure_ascii=False, indent=2)
        # ROI
        hr = self.hand_rect
        self.cfg.data["roi"]["hand_region_self"] = {"x": hr[0], "y": hr[1], "w": hr[2] - hr[0], "h": hr[3] - hr[1]}
        pools = {}
        for label in self.cfg.player_labels:
            if label in self.pool_rects:
                r = self.pool_rects[label]
                pools[label] = {"x": r[0], "y": r[1], "w": r[2] - r[0], "h": r[3] - r[1]}
            else:
                pools[label] = None
        self.cfg.data["roi"]["played_pools"] = pools
        self.cfg.save()
        # 己的出牌池不识别（自己打牌手动记录），只提示其余玩家缺池
        self_label = self.cfg.player_labels[0]
        missing = [l for l, v in pools.items() if v is None and l != self_label]
        msg = f"已保存 {saved} 个模板到 templates/，ROI 已写入 config.json。"
        if missing:
            msg += f"\n未框选的出牌池：{', '.join(missing)}"
        messagebox.showinfo("保存完成", msg)


def main():
    cfg = ConfigManager()
    root = tk.Tk()
    TemplateBuilder(root, cfg)
    root.geometry("1500x780")
    root.mainloop()


if __name__ == "__main__":
    main()
