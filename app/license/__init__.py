"""卡密授权门面（预留入口 + 定时心跳 + 核心路径暗桩校验）。

如何切换为正式卡密模式（后续对接发卡/鉴权后端时仅需改此处配置）：
  1. 将 LICENSE_MODE 改为 "remote"
  2. 填写 LICENSE_API_BASE（你的鉴权接口域名，如 "https://auth.example.com"）
  3. 填写 LICENSE_PUBLIC_KEY_PEM（服务端 Ed25519 公钥，防本地伪造响应）
  4. 使用 Nuitka 重新编译打包，即可将鉴权逻辑与公钥一并编入原生二进制。
"""
from __future__ import annotations

import os
import threading
import time
import tkinter as tk
from typing import Callable, Optional

from ..paths import IS_FROZEN
from .hwid import get_hwid
from .models import LicenseInfo, LicenseStatus
from .provider import (
    FailClosedLicenseProvider,
    LicenseProvider,
    NullLicenseProvider,
    RemoteLicenseProvider,
    normalize_public_key_pem,
)
from .storage import is_clock_rolled_back
from .ui_dialog import show_activation_dialog

# ---- 发布开关 ----
# 注意：源码开发态默认 disabled 方便本地调试；Nuitka 正式打包态（IS_FROZEN=True）严禁使用 disabled，
# 若打包态未配置 remote + https 地址 + 有效公钥，将自动进入 FailClosedLicenseProvider 拒绝放行。
LICENSE_MODE = "disabled"          # 正式发布前改为 "remote"
LICENSE_API_BASE = ""              # 正式发布前改为 "https://auth.yourdomain.com"
LICENSE_APP_ID = "desktop-image-stats-tool"
LICENSE_PUBLIC_KEY_PEM = ""        # 可选：若留空则自动还原下方混淆内置的 Ed25519 公钥
LICENSE_HEARTBEAT_INTERVAL_S = 900 # 后台心跳间隔（秒），默认 15 分钟
LICENSE_OFFLINE_GRACE_HOURS = 24.0 # 断网离线宽限时间（小时）
LICENSE_MAX_CONSECUTIVE_NET_FAILS = 3  # 运行期间连续心跳网络失败上限（防断网永久绕过封禁/解绑）

# 内置 Ed25519 公钥主体（XOR 混淆，避免被十六进制编辑器直接搜索明文替换）
_EMBEDDED_PUBKEY_MASK = 0x5A
_EMBEDDED_PUBKEY_XOR = (
    23, 25, 53, 45, 24, 11, 3, 30, 17, 104, 12, 45, 27, 35, 31, 27,
    16, 22, 117, 109, 14, 34, 111, 34, 46, 2, 44, 10, 3, 113, 12, 2,
    50, 2, 62, 41, 99, 109, 21, 10, 8, 29, 98, 110, 12, 51, 15, 20,
    8, 14, 16, 0, 28, 32, 27, 51, 54, 44, 15, 103,
)


def get_effective_public_key_pem() -> str:
    """获取当前生效的完整 Ed25519 PEM 公钥（优先读取显式配置，否则解码内置混淆公钥）。"""
    if (LICENSE_PUBLIC_KEY_PEM or "").strip():
        return normalize_public_key_pem(LICENSE_PUBLIC_KEY_PEM)
    raw = bytes(b ^ _EMBEDDED_PUBKEY_MASK for b in _EMBEDDED_PUBKEY_XOR).decode("ascii")
    return normalize_public_key_pem(raw)


class LicenseManager:
    """进程级授权管理器：提供启动门禁、后台心跳、核心路径暗桩校验。"""

    def __init__(self, provider: Optional[LicenseProvider] = None):
        self.hwid = get_hwid()
        self.provider: LicenseProvider = provider or self._build_default_provider()
        self._info: LicenseInfo = LicenseInfo(status=LicenseStatus.MISSING, hwid=self.hwid)
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._hb_thread: Optional[threading.Thread] = None
        self._last_integrity_ok_mono: float = 0.0
        self._last_integrity_sig: str = ""

    @staticmethod
    def _build_default_provider() -> LicenseProvider:
        mode = LICENSE_MODE
        api_base = LICENSE_API_BASE
        pub_key = get_effective_public_key_pem()
        # 仅在源码开发态允许环境变量覆盖，方便本地联调；Nuitka 打包后忽略环境变量防篡改
        if not IS_FROZEN:
            mode = os.environ.get("GOUJI_LICENSE_MODE", mode).strip()
            api_base = os.environ.get("GOUJI_LICENSE_API_BASE", api_base).strip()
            pub_key_file = os.environ.get("GOUJI_LICENSE_PUBLIC_KEY_FILE", "").strip()
            if pub_key_file and os.path.isfile(pub_key_file):
                with open(pub_key_file, "r", encoding="utf-8") as f:
                    pub_key = normalize_public_key_pem(f.read())
            else:
                env_pub = os.environ.get("GOUJI_LICENSE_PUBLIC_KEY_PEM", "").strip()
                if env_pub:
                    pub_key = normalize_public_key_pem(env_pub)

        if mode == "remote" and api_base:
            if not pub_key:
                return FailClosedLicenseProvider("授权公钥未配置，拒绝运行")
            return RemoteLicenseProvider(
                api_base=api_base,
                app_id=LICENSE_APP_ID,
                public_key_pem=pub_key,
                offline_grace_hours=LICENSE_OFFLINE_GRACE_HOURS,
                require_signature=True,
                enforce_https=IS_FROZEN,
            )

        # 正式打包态绝不允许落回 NullLicenseProvider 免验证放行
        if IS_FROZEN:
            return FailClosedLicenseProvider("正式版未正确启用卡密验证配置，程序拒绝运行")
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

    def open_license_dialog(self, root: tk.Tk) -> bool:
        """从主界面主动打开授权窗口（查看机器码 / 续费更换卡密）。"""
        cur = self.current_info
        hint = f"当前授权：{cur.summary_text}" if cur.is_active else (cur.message or "请输入新卡密激活")
        return show_activation_dialog(root, self, initial_message=hint)

    def start_heartbeat(
        self,
        on_invalid: Optional[Callable[[LicenseInfo], None]] = None,
        on_refresh: Optional[Callable[[LicenseInfo], None]] = None,
    ) -> None:
        """入口 2：后台定时心跳（检查封禁/顶号/到期/续期）。"""
        if not self.is_enabled:
            return
        if self._hb_thread is not None and self._hb_thread.is_alive():
            return
        self._stop_evt.clear()

        def _loop():
            consecutive_net_fails = 0
            offline_grace_s = float(getattr(self.provider, "offline_grace_s", LICENSE_OFFLINE_GRACE_HOURS * 3600.0))
            while not self._stop_evt.wait(LICENSE_HEARTBEAT_INTERVAL_S):
                cur = self.current_info
                if not cur.is_active:
                    if on_invalid:
                        on_invalid(cur)
                    return
                refreshed = self.provider.heartbeat(cur, self.hwid)
                if refreshed.status == LicenseStatus.NETWORK_ERROR:
                    consecutive_net_fails += 1
                    # 检查：连续失败达到上限，或距离上次服务端签名时间已超过离线宽限期 -> 强制踢下线
                    offline_elapsed = (time.time() - cur.last_server_ts) if cur.last_server_ts > 0 else float("inf")
                    over_grace = offline_elapsed > offline_grace_s
                    if consecutive_net_fails < LICENSE_MAX_CONSECUTIVE_NET_FAILS and not over_grace:
                        continue
                    fail_info = LicenseInfo(
                        status=LicenseStatus.NETWORK_ERROR,
                        message="长时间无法连接授权服务器，授权已暂停，请检查网络后重新验证",
                        hwid=self.hwid,
                    )
                    with self._lock:
                        self._info = fail_info
                    print(f"[授权] 心跳连续失败({consecutive_net_fails}次)或超出离线宽限期，已强制下线")
                    if on_invalid:
                        on_invalid(fail_info)
                    return

                consecutive_net_fails = 0
                with self._lock:
                    self._info = refreshed
                    self._last_integrity_ok_mono = 0.0
                if not refreshed.is_active:
                    print(f"[授权] 心跳校验失效：{refreshed.message}")
                    if on_invalid:
                        on_invalid(refreshed)
                    return
                if on_refresh:
                    on_refresh(refreshed)

        self._hb_thread = threading.Thread(target=_loop, daemon=True, name="license-heartbeat")
        self._hb_thread.start()

    def stop_heartbeat(self) -> None:
        self._stop_evt.set()

    def guard_check(self) -> bool:
        """入口 3：业务关键路径暗桩校验（零网络开销、复验签名载荷与时钟）。"""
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
            offline_grace_s = float(getattr(self.provider, "offline_grace_s", LICENSE_OFFLINE_GRACE_HOURS * 3600.0))
            if info.last_server_ts > 0 and (time.time() - info.last_server_ts) > offline_grace_s:
                self._info = LicenseInfo(
                    status=LicenseStatus.NETWORK_ERROR,
                    message="已超出离线宽限期，请联网验证",
                    hwid=self.hwid,
                )
                return False
            # 每 5 秒（或凭证变更时）复验内存中服务端签名的完整性，防止直接修改内存状态绕过
            now_mono = time.monotonic()
            if (now_mono - self._last_integrity_ok_mono) >= 5.0 or info.signature != self._last_integrity_sig:
                if not self.provider.verify_info_integrity(info, self.hwid):
                    self._info = LicenseInfo(
                        status=LicenseStatus.INVALID,
                        message="授权凭证完整性校验失败",
                        hwid=self.hwid,
                    )
                    return False
                self._last_integrity_ok_mono = now_mono
                self._last_integrity_sig = info.signature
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
    "get_effective_public_key_pem",
    "LicenseInfo",
    "LicenseStatus",
    "LicenseProvider",
    "NullLicenseProvider",
    "FailClosedLicenseProvider",
    "RemoteLicenseProvider",
    "LicenseManager",
    "get_license_manager",
    "get_hwid",
]
