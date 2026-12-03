"""卡密授权门面（预留入口 + 定时心跳 + 核心路径暗桩校验）。

如何切换为正式卡密模式（后续对接发卡/鉴权后端时仅需改此处配置）：
  1. 将 LICENSE_MODE 改为 "remote"
  2. 填写 LICENSE_API_BASE（你的鉴权接口域名，如 "https://auth.example.com"）
  3. 填写 LICENSE_PUBLIC_KEY_PEM（服务端 Ed25519 公钥，防本地伪造响应）
  4. 使用 Nuitka 重新编译打包，即可将鉴权逻辑与公钥一并编入原生二进制。
"""
from __future__ import annotations

import threading
import time
import tkinter as tk
from typing import Callable, Optional

from .hwid import get_hwid
from .models import LicenseInfo, LicenseStatus
from .provider import LicenseProvider, NullLicenseProvider, RemoteLicenseProvider
from .storage import is_clock_rolled_back
from .ui_dialog import show_activation_dialog

# ---- 发布开关（当前为预留状态：disabled = 直接放行） ----
LICENSE_MODE = "disabled"          # "disabled" | "remote"
LICENSE_API_BASE = ""              # 例如 "https://auth.yourdomain.com"
LICENSE_APP_ID = "desktop-image-stats-tool"
LICENSE_PUBLIC_KEY_PEM = ""        # Ed25519 PEM 公钥（建议编译前注入，不要放外部明文文件）
LICENSE_HEARTBEAT_INTERVAL_S = 900 # 后台心跳间隔（秒），默认 15 分钟
LICENSE_OFFLINE_GRACE_HOURS = 24.0 # 断网离线宽限时间（小时）


class LicenseManager:
    """进程级授权管理器：提供启动门禁、后台心跳、核心路径暗桩校验。"""

    def __init__(self, provider: Optional[LicenseProvider] = None):
        self.hwid = get_hwid()
        self.provider: LicenseProvider = provider or self._build_default_provider()
        self._info: LicenseInfo = LicenseInfo(status=LicenseStatus.MISSING, hwid=self.hwid)
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._hb_thread: Optional[threading.Thread] = None

    @staticmethod
    def _build_default_provider() -> LicenseProvider:
        if LICENSE_MODE == "remote" and LICENSE_API_BASE:
            return RemoteLicenseProvider(
                api_base=LICENSE_API_BASE,
                app_id=LICENSE_APP_ID,
                public_key_pem=LICENSE_PUBLIC_KEY_PEM,
                offline_grace_hours=LICENSE_OFFLINE_GRACE_HOURS,
            )
        return NullLicenseProvider()

    @property
    def is_enabled(self) -> bool:
        return not isinstance(self.provider, NullLicenseProvider)

    @property
    def current_info(self) -> LicenseInfo:
        with self._lock:
            return self._info

    def verify_startup(self) -> LicenseInfo:
        info = self.provider.verify_cached(self.hwid)
        with self._lock:
            self._info = info
        return info

    def activate(self, card_key: str) -> LicenseInfo:
        info = self.provider.activate(card_key, self.hwid)
        with self._lock:
            self._info = info
        return info

    def require_license(self, root: tk.Tk) -> bool:
        """入口 1：启动门禁。先验本地缓存；未通过则弹出卡密激活窗。"""
        info = self.verify_startup()
        if info.is_active:
            if self.is_enabled:
                print(f"[授权] 校验通过：{info.summary_text}")
            return True
        ok = show_activation_dialog(root, self, initial_message=info.message)
        if ok:
            print(f"[授权] 激活成功：{self.current_info.summary_text}")
        return ok

    def start_heartbeat(self, on_invalid: Optional[Callable[[LicenseInfo], None]] = None) -> None:
        """入口 2：后台定时心跳（检查封禁/顶号/到期）。"""
        if not self.is_enabled:
            return
        if self._hb_thread is not None and self._hb_thread.is_alive():
            return
        self._stop_evt.clear()

        def _loop():
            while not self._stop_evt.wait(LICENSE_HEARTBEAT_INTERVAL_S):
                cur = self.current_info
                if not cur.is_active:
                    if on_invalid:
                        on_invalid(cur)
                    return
                refreshed = self.provider.heartbeat(cur, self.hwid)
                if refreshed.status == LicenseStatus.NETWORK_ERROR:
                    # 短暂网络抖动不立即踢下线，等下次心跳或本地过期再处理
                    continue
                with self._lock:
                    self._info = refreshed
                if not refreshed.is_active:
                    print(f"[授权] 心跳校验失效：{refreshed.message}")
                    if on_invalid:
                        on_invalid(refreshed)
                    return

        self._hb_thread = threading.Thread(target=_loop, daemon=True, name="license-heartbeat")
        self._hb_thread.start()

    def stop_heartbeat(self) -> None:
        self._stop_evt.set()

    def guard_check(self) -> bool:
        """入口 3：业务关键路径暗桩校验（零网络开销、不阻塞 UI）。"""
        if not self.is_enabled:
            return True
        with self._lock:
            info = self._info
            if not info.is_active:
                return False
            if is_clock_rolled_back(info.last_server_ts):
                self._info = LicenseInfo(
                    status=LicenseStatus.CLOCK_TAMPERED,
                    message="检测到系统时间异常",
                    hwid=self.hwid,
                )
                return False
            if info.expires_at is not None and time.time() > info.expires_at:
                self._info = LicenseInfo(
                    status=LicenseStatus.EXPIRED,
                    message="授权已到期",
                    hwid=self.hwid,
                )
                return False
            return True


_DEFAULT_MANAGER: Optional[LicenseManager] = None


def get_license_manager() -> LicenseManager:
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        _DEFAULT_MANAGER = LicenseManager()
    return _DEFAULT_MANAGER


__all__ = [
    "LICENSE_MODE",
    "LICENSE_API_BASE",
    "LICENSE_APP_ID",
    "LICENSE_PUBLIC_KEY_PEM",
    "LicenseInfo",
    "LicenseStatus",
    "LicenseProvider",
    "NullLicenseProvider",
    "RemoteLicenseProvider",
    "LicenseManager",
    "get_license_manager",
    "get_hwid",
]
