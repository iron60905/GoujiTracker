"""录屏模块：把游戏窗口渲染区整帧录成 mp4，供 replay.py / verify_transfer.py 离线回测。

ScreenRecorder 在后台线程按固定 fps 抓取游戏窗口渲染区整帧写入视频。
优先使用 DWM PrintWindow 后台直抓 render_hwnd（与识别同源、零遮挡、无模拟器边框）；
不支持时回退独立 mss 实例抓屏，不占用主视觉轮询的共享线程锁。
"""
import atexit
import os
import threading
import time

import cv2
import mss
import numpy as np

from .paths import DATA_ROOT, RECORDINGS_DIR
from .repair_mp4 import repair_dir
from .window_capture import BackgroundWindowCapturer

OUT_DIR_DEFAULT = RECORDINGS_DIR


def _mss_to_bgr(shot):
    """mss 返回 BGRA；VideoWriter 需要 OpenCV BGR。"""
    return cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)


class ScreenRecorder:
    def __init__(self, engine, lock=None, out_dir=None, fps=None):
        self.engine = engine
        self.lock = lock
        cfg = engine.config.data.get("recorder", {}) or {}
        out = out_dir or cfg.get("out_dir") or OUT_DIR_DEFAULT
        self.out_dir = out if os.path.isabs(out) else os.path.join(DATA_ROOT, out)
        self.fps = int(fps or cfg.get("fps") or 10)
        self._writer = None
        self._thread = None
        self._stop = threading.Event()
        self.path = None          # 当前/上次录制文件路径
        self._frames = 0
        # 独立 mss 与后台抓屏实例：录屏线程不与视觉轮询共享 self.lock
        self.sct = mss.MSS()
        self._bg_capturer = BackgroundWindowCapturer()
        # 程序正常退出（含 Ctrl+C/关 GUI）时收尾视频，避免生成没有 moov 索引的坏文件
        atexit.register(self.stop)

    @property
    def recording(self):
        return bool(
            (self._writer is not None or (self._thread is not None and self._thread.is_alive()))
            and not self._stop.is_set()
        )

    def toggle(self):
        """开/关录制；返回本次录制文件路径（停止时）或 None（刚开始时）。"""
        if self.recording:
            return self.stop()
        self.start()
        return None

    def start(self):
        if self.recording:
            return
        # 自愈：上次进程被直接关闭遗留的损坏 mp4（缺 moov 索引）先修复
        try:
            repair_dir(self.out_dir)
        except Exception as e:
            print(f"[录屏] 历史文件修复跳过：{e}")
        os.makedirs(self.out_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(self.out_dir, f"game_{ts}.mp4")
        self._frames = 0
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        print(f"[录屏] 开始录制 -> {self.path}")

    def stop(self):
        if not self.recording:
            return None
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=8)
        self._thread = None
        if self._writer:
            self._writer.release()
            self._writer = None
        msg = f"[录屏] 已停止：{self.path}（{self._frames} 帧）"
        print(msg)
        return self.path

    def _run(self):
        interval = 1.0 / max(1, self.fps)
        next_t = time.time()
        while not self._stop.is_set():
            try:
                # 窗口不在 → 跳过该帧（不录全屏桌面）
                frame = self._grab_frame()
                if frame is not None and frame.size > 0:
                    self._write(frame)
            except Exception as e:
                print(f"[录屏] {e}")
            next_t += interval
            delay = next_t - time.time()
            if delay > 0:
                time.sleep(delay)

    def _grab_frame(self):
        """抓游戏窗口渲染区整帧（不占共享锁，不与记牌轮询互相卡死）。

        优先用 DWM PrintWindow 后台直抓 render_hwnd（与识别同源、零遮挡、无模拟器边框）；
        不支持时自动回退独立 mss 实例抓取 render_hwnd 客户区。
        """
        m = self.engine.find_game_window_match()
        if m is None:
            return None
        try:
            if getattr(self.engine, "_capture_mode", "auto") != "mss":
                bg = self._bg_capturer.grab_window_client(m.top_hwnd, m.render_hwnd)
                if bg is not None and bg.size > 0:
                    return bg
            x, y, w, h = self.engine.window_client_rect(m.render_hwnd)
            if w > 0 and h > 0:
                shot = self.sct.grab({"left": x, "top": y, "width": w, "height": h})
                return _mss_to_bgr(shot)
        except Exception:
            pass
        return None

    def _write(self, frame):
        h, w = frame.shape[:2]
        if self._writer is None:
            self._writer = cv2.VideoWriter(
                self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            if not self._writer.isOpened():
                print("[录屏] 无法写入视频文件，已停止")
                self._stop.set()
                return
            self._writer_w, self._writer_h = w, h
        if w != self._writer_w or h != self._writer_h:
            # 录制中窗口尺寸变化：缩到首次尺寸，保证视频合法（回放仍按 ROI 缩放）
            frame = cv2.resize(frame, (self._writer_w, self._writer_h),
                               interpolation=cv2.INTER_AREA)
        self._writer.write(frame)
        self._frames += 1
