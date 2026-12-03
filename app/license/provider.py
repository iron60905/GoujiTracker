"""卡密校验提供者（Provider 策略模式）。

当前默认使用 NullLicenseProvider（零侵入、直接放行，不影响开发与免费版使用）。
后续上线商业化卡密时，只需将 RemoteLicenseProvider 的 api_base 与服务端公钥
填入 app/license/__init__.py 即可无缝切换，无需改动主程序任何业务代码。
"""
from __future__ import annotations

import base64
import hashlib
import json
import secrets
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from ..paths import APP_VERSION
from .models import LicenseInfo, LicenseStatus, mask_card_key
from .storage import clear_credential, is_clock_rolled_back, load_credential, save_credential


class LicenseProvider(ABC):
    """卡密校验抽象接口。"""

    @abstractmethod
    def verify_cached(self, hwid: str) -> LicenseInfo:
        """启动时校验本地缓存的授权凭证。"""

    @abstractmethod
    def activate(self, card_key: str, hwid: str) -> LicenseInfo:
        """用户输入卡密后向服务端发起激活。"""

    @abstractmethod
    def heartbeat(self, info: LicenseInfo, hwid: str) -> LicenseInfo:
        """后台定时心跳：检查单卡多开/顶号、服务端封禁、到期状态。"""


class NullLicenseProvider(LicenseProvider):
    """默认空实现：直接放行，用于开发期或免费分发版。"""

    def verify_cached(self, hwid: str) -> LicenseInfo:
        return LicenseInfo(
            status=LicenseStatus.VALID,
            message="免验证模式",
            plan_name="免费版",
            hwid=hwid,
            is_bypass=True,
        )

    def activate(self, card_key: str, hwid: str) -> LicenseInfo:
        return self.verify_cached(hwid)

    def heartbeat(self, info: LicenseInfo, hwid: str) -> LicenseInfo:
        return info


class RemoteLicenseProvider(LicenseProvider):
    """远程卡密服务端校验实现（标准库 urllib，零额外依赖）。

    约定服务端 HTTP JSON 协议：
      1. POST {api_base}/api/v1/license/activate
         请求：{ "app_id", "app_version", "card_key", "hwid", "nonce", "ts" }
         响应：{
           "ok": true,
           "message": "激活成功",
           "data": {
             "token": "...",
             "plan_name": "月卡",
             "expires_at": 1799999999,
             "server_ts": 1790000000,
             "hwid": "...",
             "nonce": "..."
           },
           "signature": "<base64(Ed25519/RSA 签名)>"
         }
      2. POST {api_base}/api/v1/license/heartbeat
         请求：{ "app_id", "app_version", "token", "hwid", "nonce", "ts" }
         响应：同上；若服务端返回 revoked=true 则强制下线并清空本地凭证。
    """

    def __init__(
        self,
        api_base: str,
        app_id: str = "desktop-image-stats-tool",
        public_key_pem: str = "",
        offline_grace_hours: float = 24.0,
        timeout_s: float = 8.0,
    ):
        self.api_base = api_base.rstrip("/")
        self.app_id = app_id
        self.public_key_pem = public_key_pem.strip()
        self.offline_grace_s = max(0.0, float(offline_grace_hours) * 3600.0)
        self.timeout_s = float(timeout_s)

    def _verify_signature(self, data: Dict[str, Any], signature_b64: str) -> bool:
        """校验服务端返回包的非对称签名（防本地 hosts/Fiddler 伪造响应）。

        上线前安装 cryptography 并在配置中填入 Ed25519 公钥即可自动生效；
        未配置公钥时仅做结构完整性校验（便于内网联调）。
        """
        if not self.public_key_pem:
            return True
        if not signature_b64:
            return False
        try:
            from cryptography.hazmat.primitives.serialization import load_pem_public_key  # type: ignore
            canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            sig = base64.b64decode(signature_b64)
            pub = load_pem_public_key(self.public_key_pem.encode("utf-8"))
            pub.verify(sig, canonical)
            return True
        except Exception:
            return False

    def _post_json(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.api_base}{path}"
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "User-Agent": f"DesktopImageStatsTool/{APP_VERSION}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _parse_server_response(
        self,
        resp: Dict[str, Any],
        expected_hwid: str,
        expected_nonce: str,
        card_key_masked: str = "",
    ) -> LicenseInfo:
        if not isinstance(resp, dict):
            return LicenseInfo(status=LicenseStatus.INVALID, message="服务端响应格式异常", hwid=expected_hwid)

        if resp.get("revoked"):
            clear_credential()
            return LicenseInfo(
                status=LicenseStatus.REVOKED,
                message=str(resp.get("message") or "授权已被停用或已在其他设备登录"),
                hwid=expected_hwid,
            )

        if not resp.get("ok"):
            return LicenseInfo(
                status=LicenseStatus.INVALID,
                message=str(resp.get("message") or "卡密无效或已过期"),
                hwid=expected_hwid,
            )

        data = resp.get("data") or {}
        sig = str(resp.get("signature") or "")
        if not self._verify_signature(data, sig):
            return LicenseInfo(status=LicenseStatus.INVALID, message="授权签名校验失败", hwid=expected_hwid)

        if data.get("nonce") and data.get("nonce") != expected_nonce:
            return LicenseInfo(status=LicenseStatus.INVALID, message="防重放校验失败（nonce 不匹配）", hwid=expected_hwid)

        if data.get("hwid") and data.get("hwid") != expected_hwid:
            return LicenseInfo(status=LicenseStatus.INVALID, message="该卡密已绑定其他设备", hwid=expected_hwid)

        expires_at = data.get("expires_at")
        expires_f = float(expires_at) if expires_at is not None else None
        server_ts = float(data.get("server_ts") or time.time())
        if expires_f is not None and server_ts > expires_f:
            clear_credential()
            return LicenseInfo(status=LicenseStatus.EXPIRED, message="卡密已过期", hwid=expected_hwid)

        info = LicenseInfo(
            status=LicenseStatus.VALID,
            message=str(resp.get("message") or "授权有效"),
            card_key_masked=card_key_masked or str(data.get("card_key_masked") or ""),
            plan_name=str(data.get("plan_name") or "标准版"),
            expires_at=expires_f,
            hwid=expected_hwid,
            token=str(data.get("token") or ""),
            signature=sig,
            last_server_ts=server_ts,
        )
        save_credential(
            {
                "token": info.token,
                "signature": info.signature,
                "plan_name": info.plan_name,
                "card_key_masked": info.card_key_masked,
                "expires_at": info.expires_at,
                "last_server_ts": info.last_server_ts,
                "hwid": expected_hwid,
                "digest": hashlib.sha256(f"{info.token}:{expected_hwid}".encode("utf-8")).hexdigest(),
            },
            hwid=expected_hwid,
        )
        return info

    def verify_cached(self, hwid: str) -> LicenseInfo:
        cached = load_credential(hwid)
        if not cached or not cached.get("token"):
            return LicenseInfo(status=LicenseStatus.MISSING, message="请输入卡密激活", hwid=hwid)

        last_ts = float(cached.get("last_server_ts") or 0.0)
        if is_clock_rolled_back(last_ts):
            return LicenseInfo(status=LicenseStatus.CLOCK_TAMPERED, message="检测到系统时间异常，请校准时间后重试", hwid=hwid)

        expires_at = cached.get("expires_at")
        expires_f = float(expires_at) if expires_at is not None else None
        if expires_f is not None and time.time() > expires_f:
            return LicenseInfo(status=LicenseStatus.EXPIRED, message="授权已过期，请续费或更换卡密", hwid=hwid)

        # 启动时尝试联机心跳刷新；若暂时断网但在离线宽限期内则允许离线进入
        candidate = LicenseInfo(
            status=LicenseStatus.VALID,
            card_key_masked=str(cached.get("card_key_masked") or ""),
            plan_name=str(cached.get("plan_name") or ""),
            expires_at=expires_f,
            hwid=hwid,
            token=str(cached.get("token") or ""),
            signature=str(cached.get("signature") or ""),
            last_server_ts=last_ts,
        )
        refreshed = self.heartbeat(candidate, hwid)
        if refreshed.status == LicenseStatus.NETWORK_ERROR:
            saved_at = float(cached.get("saved_at") or last_ts or 0.0)
            if self.offline_grace_s > 0 and (time.time() - saved_at) <= self.offline_grace_s:
                candidate.message = "离线宽限模式"
                return candidate
        return refreshed

    def activate(self, card_key: str, hwid: str) -> LicenseInfo:
        key = (card_key or "").strip()
        if not key:
            return LicenseInfo(status=LicenseStatus.INVALID, message="请输入卡密", hwid=hwid)
        nonce = secrets.token_hex(12)
        try:
            resp = self._post_json(
                "/api/v1/license/activate",
                {
                    "app_id": self.app_id,
                    "app_version": APP_VERSION,
                    "card_key": key,
                    "hwid": hwid,
                    "nonce": nonce,
                    "ts": int(time.time()),
                },
            )
            return self._parse_server_response(resp, hwid, nonce, card_key_masked=mask_card_key(key))
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return LicenseInfo(status=LicenseStatus.NETWORK_ERROR, message=f"无法连接授权服务器：{e}", hwid=hwid)
        except Exception as e:
            return LicenseInfo(status=LicenseStatus.INVALID, message=f"激活异常：{e}", hwid=hwid)

    def heartbeat(self, info: LicenseInfo, hwid: str) -> LicenseInfo:
        if not info.token:
            return LicenseInfo(status=LicenseStatus.MISSING, message="缺少授权令牌", hwid=hwid)
        nonce = secrets.token_hex(12)
        try:
            resp = self._post_json(
                "/api/v1/license/heartbeat",
                {
                    "app_id": self.app_id,
                    "app_version": APP_VERSION,
                    "token": info.token,
                    "hwid": hwid,
                    "nonce": nonce,
                    "ts": int(time.time()),
                },
            )
            return self._parse_server_response(resp, hwid, nonce, card_key_masked=info.card_key_masked)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return LicenseInfo(status=LicenseStatus.NETWORK_ERROR, message=f"网络校验失败：{e}", hwid=hwid)
        except Exception as e:
            return LicenseInfo(status=LicenseStatus.INVALID, message=f"心跳校验异常：{e}", hwid=hwid)
