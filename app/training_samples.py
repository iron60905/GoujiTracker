"""训练素材采集：直接保存当前 5 个出牌池 ROI 为 PNG。"""
import os
import time

import cv2

from .paths import DATA_ROOT


def _safe_name(text):
    bad = '<>:"/\\|?*'
    return "".join("_" if ch in bad else ch for ch in str(text))


class PoolSampleCollector:
    """从实盘窗口直接抓出牌池 ROI，避免 mp4 编码损失。"""

    def __init__(self, engine, config, lock=None):
        self.engine = engine
        self.config = config
        self.lock = lock

    def _out_root(self):
        cfg = self.config.data.get("training_samples") or {}
        out = cfg.get("out_dir") or "training_samples/pools"
        return out if os.path.isabs(out) else os.path.join(DATA_ROOT, out)

    def _grab_regions(self):
        regions = self.engine.grab_pool_regions()
        if regions is not None:
            return regions, "direct"

        frame, (ox, oy) = self.engine.grab_game()
        pools = self.config.data.get("roi", {}).get("played_pools") or {}
        regions = {}
        for label, roi in pools.items():
            if not roi:
                continue
            img = self.engine.crop_roi(frame, ox, oy, roi)
            if img is not None and img.size > 0:
                regions[label] = img
        return regions, "frame"

    def capture(self):
        """保存当前出牌池 PNG，返回 {dir, files, count, source}。"""
        if self.lock is None:
            regions, source = self._grab_regions()
        else:
            with self.lock:
                regions, source = self._grab_regions()
        if not regions:
            raise RuntimeError("没有抓到出牌池 ROI，请检查游戏窗口和 played_pools 配置。")

        ts = time.strftime("%Y%m%d_%H%M%S")
        ms = int((time.time() % 1) * 1000)
        sample_id = f"{ts}_{ms:03d}"
        out_dir = os.path.join(self._out_root(), sample_id)
        os.makedirs(out_dir, exist_ok=True)

        files = []
        for label, img in regions.items():
            path = os.path.join(out_dir, f"{sample_id}_{_safe_name(label)}.png")
            ok, buf = cv2.imencode(".png", img)
            if not ok:
                raise RuntimeError(f"PNG 编码失败：{label}")
            buf.tofile(path)
            files.append(path)

        manifest = os.path.join(out_dir, "manifest.txt")
        with open(manifest, "w", encoding="utf-8") as f:
            f.write(f"id={sample_id}\n")
            f.write(f"source={source}\n")
            for path in files:
                f.write(os.path.basename(path) + "\n")

        return {
            "dir": out_dir,
            "files": files,
            "count": len(files),
            "source": source,
        }
