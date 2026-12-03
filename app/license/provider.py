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

from ..paths import APP_VERSION, IS_FROZEN
from .models import LicenseInfo, LicenseStatus, mask_card_key
from .storage import clear_credential, is_clock_rolled_back, load_credential, save_credential


def normalize_public_key_pem(raw: str) -> str:
    """规范化 Ed25519 公钥：兼容完整 PEM 与纯 Base64 单行体。"""
    s = (raw or "").strip()
    if not s:
        return ""
    if "-----BEGIN" in s:
        return s
    body = "".join(s.split())
    return f"-----BEGIN PUBLIC KEY-----\n{body}\n-----END PUBLIC KEY-----\n"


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

    def verify_info_integrity(self, info: LicenseInfo, hwid: str) -> bool:
        """校验内存中 LicenseInfo 的完整性（供暗桩复验，防内存篡改）。"""
        return True


class FailClosedLicenseProvider(LicenseProvider):
    """安全默认拒绝提供者：用于打包态配置缺失或异常时，绝不静默放行。"""

    def __init__(self, reason: str = "授权配置异常，程序拒绝运行"):
        self.reason = reason

    def verify_cached(self, hwid: str) -> LicenseInfo:
        return LicenseInfo(status=LicenseStatus.INVALID, message=self.reason, hwid=hwid)

    def activate(self, card_key: str, hwid: str) -> LicenseInfo:
        return LicenseInfo(status=LicenseStatus.INVALID, message=self.reason, hwid=hwid)

    def heartbeat(self, info: LicenseInfo, hwid: str) -> LicenseInfo:
        return LicenseInfo(status=LicenseStatus.INVALID, message=self.reason, hwid=hwid)

    def verify_info_integrity(self, info: LicenseInfo, hwid: str) -> bool:
        return False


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
        require_signature: bool = True,
        credential_path: Optional[str] = None,
        enforce_https: Optional[bool] = None,
    ):
        self.api_base = api_base.rstrip("/")
        self.app_id = app_id
        self.public_key_pem = normalize_public_key_pem(public_key_pem)
        self.offline_grace_s = max(0.0, float(offline_grace_hours) * 3600.0)
        self.timeout_s = float(timeout_s)
        self.require_signature = bool(require_signature)
        self.credential_path = credential_path
        self.enforce_https = bool(IS_FROZEN if enforce_https is None else enforce_https)
        # 禁用系统代理（防 Fiddler/Charles 等自动代理抓包监听明文请求体）
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _verify_signature(self, data: Dict[str, Any], signature_b64: str) -> bool:
        """校验服务端返回包的 Ed25519 非对称签名（防本地 hosts/代理伪造响应）。

        正式模式默认 require_signature=True：若未配置公钥或缺少签名直接拒绝。
        """
        if not self.public_key_pem:
            return not self.require_signature
        if not signature_b64 or not isinstance(data, dict):
            return False
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey  # type: ignore
            from cryptography.hazmat.primitives.serialization import load_pem_public_key  # type: ignore
            canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            sig = base64.b64decode(signature_b64)
            pub = load_pem_public_key(self.public_key_pem.encode("utf-8"))
            if not isinstance(pub, Ed25519PublicKey):
                return False
            pub.verify(sig, canonical)
            return True
        except Exception:
            return False

    def verify_info_integrity(self, info: LicenseInfo, hwid: str) -> bool:
        """复验内存中的服务端签名载荷，防止直接改写内存状态字段绕过暗桩。"""
        if not self.require_signature:
            return True
        payload = info.signed_payload
        if not isinstance(payload, dict) or not info.signature:
            return False
        if not self._verify_signature(payload, info.signature):
            return False
        if payload.get("hwid") != hwid:
            return False
        signed_app_id = str(payload.get("app_id") or "").strip()
        if signed_app_id and signed_app_id != self.app_id:
            return False
        signed_exp = payload.get("expires_at")
        signed_exp_f = float(signed_exp) if signed_exp is not None else None
        if signed_exp_f != info.expires_at:
            return False
        try:
            signed_ts = float(payload.get("server_ts"))
        except (TypeError, ValueError):
            return False
        if signed_ts <= 0 or signed_ts != info.last_server_ts:
            return False
        return True

    def _save_cred(self, payload: Dict[str, Any], hwid: str) -> None:
        if self.credential_path:
            save_credential(payload, hwid=hwid, path=self.credential_path)
        else:
            save_credential(payload, hwid=hwid)

    def _load_cred(self, hwid: str) -> Optional[Dict[str, Any]]:
        if self.credential_path:
            return load_credential(hwid, path=self.credential_path)
        return load_credential(hwid)

    def _clear_cred(self) -> None:
        if self.credential_path:
            clear_credential(path=self.credential_path)
        else:
            clear_credential()

    def _post_json(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        if self.enforce_https and not self.api_base.lower().startswith("https://"):
            raise ValueError("正式环境仅允许 HTTPS 授权地址")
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
        with self._opener.open(req, timeout=self.timeout_s) as resp:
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
            self._clear_cred()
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

        data = resp.get("data")
        if not isinstance(data, dict):
            return LicenseInfo(status=LicenseStatus.INVALID, message="服务端响应缺少数据载荷", hwid=expected_hwid)
        sig = str(resp.get("signature") or "")
        if not self._verify_signature(data, sig):
            return LicenseInfo(status=LicenseStatus.INVALID, message="授权签名校验失败", hwid=expected_hwid)

        if data.get("nonce") != expected_nonce:
            return LicenseInfo(status=LicenseStatus.INVALID, message="防重放校验失败（nonce 不匹配）", hwid=expected_hwid)

        if data.get("hwid") != expected_hwid:
            return LicenseInfo(status=LicenseStatus.INVALID, message="该卡密已绑定其他设备", hwid=expected_hwid)

        signed_app_id = str(data.get("app_id") or "").strip()
        if signed_app_id and signed_app_id != self.app_id:
            return LicenseInfo(status=LicenseStatus.INVALID, message="授权应用标识不匹配", hwid=expected_hwid)

        raw_server_ts = data.get("server_ts")
        try:
            server_ts = float(raw_server_ts)
        except (TypeError, ValueError):
            server_ts = 0.0
        if server_ts <= 0:
            return LicenseInfo(status=LicenseStatus.INVALID, message="服务端时间戳异常", hwid=expected_hwid)

        expires_at = data.get("expires_at")
        expires_f = float(expires_at) if expires_at is not None else None
        if expires_f is not None and server_ts > expires_f:
            self._clear_cred()
            return LicenseInfo(status=LicenseStatus.EXPIRED, message="卡密已过期", hwid=expected_hwid)

        token = str(data.get("token") or "")
        if not token:
            return LicenseInfo(status=LicenseStatus.INVALID, message="服务端未下发有效会话令牌", hwid=expected_hwid)

        signed_copy = dict(data)
        info = LicenseInfo(
            status=LicenseStatus.VALID,
            message=str(resp.get("message") or "授权有效"),
            card_key_masked=card_key_masked or str(data.get("card_key_masked") or ""),
            plan_name=str(data.get("plan_name") or "标准版"),
            expires_at=expires_f,
            hwid=expected_hwid,
            token=token,
            signature=sig,
            last_server_ts=server_ts,
            notice=str(data.get("notice") or ""),
            signed_payload=signed_copy,
        )
        # 持久化服务端原始签名载荷 + 签名，离线校验时必须先通过 Ed25519 验签
        self._save_cred(
            {
                "signed_data": signed_copy,
                "signature": sig,
                "hwid": expected_hwid,
                "digest": hashlib.sha256(f"{info.token}:{expected_hwid}".encode("utf-8")).hexdigest(),
            },
            hwid=expected_hwid,
        )
        return info

    def verify_cached(self, hwid: str) -> LicenseInfo:
        cached = self._load_cred(hwid)
        if not cached:
            return LicenseInfo(status=LicenseStatus.MISSING, message="请输入卡密激活", hwid=hwid)

        signed_data = cached.get("signed_data")
        sig = str(cached.get("signature") or "")
        if not isinstance(signed_data, dict) or not self._verify_signature(signed_data, sig):
            self._clear_cred()
            return LicenseInfo(status=LicenseStatus.INVALID, message="本地授权凭证签名无效，请重新激活", hwid=hwid)

        token = str(signed_data.get("token") or "")
        if not token or signed_data.get("hwid") != hwid:
            self._clear_cred()
            return LicenseInfo(status=LicenseStatus.INVALID, message="本地授权凭证异常，请重新激活", hwid=hwid)

        signed_app_id = str(signed_data.get("app_id") or "").strip()
        if signed_app_id and signed_app_id != self.app_id:
            self._clear_cred()
            return LicenseInfo(status=LicenseStatus.INVALID, message="本地授权凭证应用标识不匹配，请重新激活", hwid=hwid)

        expected_digest = hashlib.sha256(f"{token}:{hwid}".encode("utf-8")).hexdigest()
        if cached.get("digest") != expected_digest or cached.get("hwid") != hwid:
            self._clear_cred()
            return LicenseInfo(status=LicenseStatus.INVALID, message="本地授权凭证完整性异常，请重新激活", hwid=hwid)

        try:
            last_ts = float(signed_data.get("server_ts"))
        except (TypeError, ValueError):
            last_ts = 0.0
        if last_ts <= 0:
            self._clear_cred()
            return LicenseInfo(status=LicenseStatus.INVALID, message="本地授权时间戳异常，请重新激活", hwid=hwid)

        if is_clock_rolled_back(last_ts):
            return LicenseInfo(status=LicenseStatus.CLOCK_TAMPERED, message="检测到系统时间异常，请校准时间后重试", hwid=hwid)

        expires_at = signed_data.get("expires_at")
        expires_f = float(expires_at) if expires_at is not None else None
        if expires_f is not None and time.time() > expires_f:
            return LicenseInfo(status=LicenseStatus.EXPIRED, message="授权已过期，请续费或更换卡密", hwid=hwid)

        # 启动时尝试联机心跳刷新；若暂时断网，仅在“基于服务端签名时间戳”的离线宽限期内允许进入
        candidate = LicenseInfo(
            status=LicenseStatus.VALID,
            card_key_masked=str(signed_data.get("card_key_masked") or ""),
            plan_name=str(signed_data.get("plan_name") or ""),
            expires_at=expires_f,
            hwid=hwid,
            token=token,
            signature=sig,
            last_server_ts=last_ts,
            notice=str(signed_data.get("notice") or ""),
            signed_payload=dict(signed_data),
        )
        refreshed = self.heartbeat(candidate, hwid)
        if refreshed.status == LicenseStatus.NETWORK_ERROR:
            # 严格以服务端签名的 last_ts 计算离线时长，绝不信任本地可篡改的 saved_at
            if self.offline_grace_s > 0 and (time.time() - last_ts) <= self.offline_grace_s:
                candidate.message = "离线宽限模式"
                return candidate
            return LicenseInfo(
                status=LicenseStatus.NETWORK_ERROR,
                message="无法连接授权服务器且已超出离线宽限期，请联网后重试",
                hwid=hwid,
            )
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
