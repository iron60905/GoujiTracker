"""本地授权凭证加密存储（Windows DPAPI + 机器码绑定 + 时钟回拨检测）。

使用 Windows 原生 CryptProtectData / CryptUnprotectData（crypt32.dll）加密落盘，
并混入当前机器码作为附加熵（entropy）：
  - 同一台机器同一用户可透明解密
  - 直接把 license.dat 复制到别的电脑无法解密
"""
from __future__ import annotations

import ctypes
import json
import os
import time
from ctypes import wintypes
from typing import Any, Dict, Optional

from ..paths import LICENSE_FILE_PATH


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _make_blob(data: bytes) -> tuple[_DATA_BLOB, ctypes.Array]:
    buf = ctypes.create_string_buffer(data, len(data))
    return _DATA_BLOB(len(data), buf), buf


def _dpapi_protect(plaintext: bytes, entropy: bytes) -> bytes:
    in_blob, _in_buf = _make_blob(plaintext)
    ent_blob, _ent_buf = _make_blob(entropy)
    out_blob = _DATA_BLOB()
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(ent_blob),
        None,
        None,
        0x01,  # CRYPTPROTECT_UI_FORBIDDEN
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError("DPAPI CryptProtectData 失败")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(ciphertext: bytes, entropy: bytes) -> bytes:
    in_blob, _in_buf = _make_blob(ciphertext)
    ent_blob, _ent_buf = _make_blob(entropy)
    out_blob = _DATA_BLOB()
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(ent_blob),
        None,
        None,
        0x01,  # CRYPTPROTECT_UI_FORBIDDEN
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError("DPAPI CryptUnprotectData 失败")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def save_credential(payload: Dict[str, Any], hwid: str, path: str = LICENSE_FILE_PATH) -> None:
    """将授权凭证加密写入本地磁盘。"""
    data = dict(payload)
    data["saved_at"] = time.time()
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    enc = _dpapi_protect(raw, hwid.encode("utf-8"))
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as f:
        f.write(enc)


def load_credential(hwid: str, path: str = LICENSE_FILE_PATH) -> Optional[Dict[str, Any]]:
    """读取并解密本地授权凭证；文件不存在或被篡改/跨机复制返回 None。"""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            enc = f.read()
        if not enc:
            return None
        raw = _dpapi_unprotect(enc, hwid.encode("utf-8"))
        obj = json.loads(raw.decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def clear_credential(path: str = LICENSE_FILE_PATH) -> None:
    """删除本地缓存凭证（用于解绑或被服务端吊销）。"""
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        pass


def is_clock_rolled_back(last_server_ts: float, tolerance_s: float = 300.0) -> bool:
    """检测本地系统时间是否明显早于上次记录的服务端时间戳（防改系统时间续命）。"""
    if last_server_ts <= 0:
        return False
    return time.time() + tolerance_s < last_server_ts
