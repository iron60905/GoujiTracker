"""卡密授权数据模型。"""
from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional


class LicenseStatus(str, Enum):
    VALID = "valid"                    # 授权有效
    MISSING = "missing"                # 未激活 / 无本地凭证
    EXPIRED = "expired"                # 已过期
    INVALID = "invalid"                # 卡密无效或签名校验失败
    REVOKED = "revoked"                # 已被服务端封禁或顶号下线
    CLOCK_TAMPERED = "clock_tampered"  # 检测到系统时间回拨
    NETWORK_ERROR = "network_error"    # 联网校验失败且超出离线宽限期


@dataclass
class LicenseInfo:
    status: LicenseStatus
    message: str = ""
    card_key_masked: str = ""
    plan_name: str = ""
    expires_at: Optional[float] = None   # Unix 时间戳；None 表示永久/免检
    hwid: str = ""
    token: str = ""
    signature: str = ""
    last_server_ts: float = 0.0
    notice: str = ""
    is_bypass: bool = False              # True 表示当前为 NullLicenseProvider 放行模式
    signed_payload: Optional[Dict[str, Any]] = None  # 服务端签名的原始 data（用于离线/内存暗桩复验）

    @property
    def is_active(self) -> bool:
        if self.status != LicenseStatus.VALID:
            return False
        if self.expires_at is not None and time.time() > self.expires_at:
            return False
        return True

    @property
    def remaining_days(self) -> Optional[float]:
        if self.expires_at is None:
            return None
        return max(0.0, (self.expires_at - time.time()) / 86400.0)

    @property
    def is_expiring_soon(self) -> bool:
        """剩余有效期不足 24 小时时返回 True（用于温和续费提醒）。"""
        days = self.remaining_days
        return days is not None and days <= 1.0

    @property
    def summary_text(self) -> str:
        if self.is_bypass:
            return "开发/免费版（未启用卡密验证）"
        if not self.is_active:
            return self.message or f"未授权（{self.status.value}）"
        if self.expires_at is None:
            return f"{self.plan_name or '永久授权'} · 永久有效"
        days = self.remaining_days or 0.0
        if days >= 1.0:
            return f"{self.plan_name or '已授权'} · 剩余 {int(days)} 天"
        hours = max(1, int(days * 24))
        return f"{self.plan_name or '已授权'} · 剩余 {hours} 小时"


def mask_card_key(card_key: str) -> str:
    """脱敏显示卡密，仅保留首尾各 4 位。"""
    s = (card_key or "").strip()
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}****{s[-4:]}"
