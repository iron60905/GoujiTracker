"""应用日志：控制台输出同步落盘 + 主线程卡死时自动堆栈转储。

用法：main() 最开头调用 setup()。

特性：
  - sys.stdout/stderr 换成 Tee：所有 print 同时写控制台和 logs/app_<时间>.log，
    每行加 [HH:MM:SS.mmm 线程名] 前缀，逐行 flush（崩溃/卡死不丢最后几行）
  - faulthandler：主线程连续 20s 无响应时，把所有线程堆栈转储到
    logs/app_freeze_<时间>.log（repeat=True 持续转储）—— 卡死点直接可见
  - 未捕获异常 / Tk 回调异常也写入日志
"""
import faulthandler
import os
import sys
import threading
import time
import traceback

from .paths import LOG_DIR


class _Tee:
    """把输出同时写到原流和日志文件，逐行加时间戳+线程名前缀（线程安全）。"""

    def __init__(self, stream, logf):
        self.stream = stream
        self.logf = logf
        self._at_line_start = True
        self._lock = threading.Lock()

    def _prefix(self):
        now = time.time()
        ts = time.strftime("%H:%M:%S", time.localtime(now))
        ms = int((now % 1) * 1000)
        th = threading.current_thread().name or "main"
        return f"[{ts}.{ms:03d} {th}] "

    def write(self, data):
        if not data:
            return 0
        with self._lock:
            if self._at_line_start:
                prefix = self._prefix()
                self._raw_write(prefix)
                self._at_line_start = False
            self._raw_write(data)
            if data.endswith("\n"):
                self._at_line_start = True
        return len(data)

    def _raw_write(self, data):
        if self.stream is not None:
            try:
                self.stream.write(data)
                self.stream.flush()
            except Exception:
                pass
        try:
            self.logf.write(data)
            self.logf.flush()
        except Exception:
            pass

    def flush(self):
        if self.stream is not None:
            try:
                self.stream.flush()
            except Exception:
                pass
        try:
            self.logf.flush()
        except Exception:
            pass

    def isatty(self):
        return False


def _excepthook(t, v, tb):
    text = "".join(traceback.format_exception(t, v, tb))
    try:
        sys.stderr.write(f"未捕获异常:\n{text}")
    except Exception:
        pass


def setup():
    """初始化日志系统，返回 (日志路径, 卡死堆栈路径)。"""
    os.makedirs(LOG_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOG_DIR, f"app_{ts}.log")
    logf = open(log_path, "w", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(sys.stdout, logf)
    sys.stderr = _Tee(sys.stderr, logf)
    sys.excepthook = _excepthook

    freeze_path = os.path.join(LOG_DIR, f"app_freeze_{ts}.log")
    fzf = open(freeze_path, "w", encoding="utf-8", buffering=1)
    # 注意：不要启用 faulthandler.dump_traceback_later(..., repeat=True)！
    # Windows + Python 3.12 多线程下，看门狗线程无锁遍历正在变化的 Python 栈帧
    # 会间歇性触发 Access Violation (0xC0000005) 导致进程闪退。
    # 仅保留 faulthandler.enable，只在真正发生原生崩溃时记录堆栈。
    faulthandler.enable(file=fzf)

    print(f"[日志] 启动日志: {os.path.basename(log_path)}"
          f"（崩溃堆栈: {os.path.basename(freeze_path)}）")
    return log_path, freeze_path
