"""Windows 机器码（HWID）采集。

纯标准库实现（无 WMI 慢查询、无外部进程闪黑框），组合：
  1. 注册表 MachineGuid（系统级稳定标识）
  2. 系统盘卷序列号（ctypes GetVolumeInformationW）
  3. CPU 架构标识（PROCESSOR_IDENTIFIER）

经 SHA-256 哈希并分段格式化，如：A1B2-C3D4-E5F6-7890-ABCD-EF12。
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
from typing import Optional

_CACHED_HWID: Optional[str] = None
_HWID_SALT = "DesktopImageStatsTool::HWID::v1"


def _read_machine_guid() -> str:
    try:
        import winreg  # type: ignore[import-not-found]
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Cryptography",
            0,
            winreg.KEY_READ | getattr(winreg, "KEY_WOW64_64KEY", 0),
        ) as key:
            val, _ = winreg.QueryValueEx(key, "MachineGuid")
            return str(val).strip()
    except Exception:
        return ""


def _read_system_volume_serial() -> str:
    try:
        sys_drive = os.environ.get("SystemDrive", "C:").rstrip("\\") + "\\"
        serial = ctypes.c_uint32(0)
        ok = ctypes.windll.kernel32.GetVolumeInformationW(
            ctypes.c_wchar_p(sys_drive),
            None,
            0,
            ctypes.byref(serial),
            None,
            None,
            None,
            0,
        )
        if ok:
            return f"{serial.value:08X}"
    except Exception:
        pass
    return ""


def _read_cpu_id() -> str:
    """优先从系统只读硬件注册表读取 CPU 型号，避免普通用户通过环境变量伪造。"""
    try:
        import winreg  # type: ignore[import-not-found]
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            0,
            winreg.KEY_READ | getattr(winreg, "KEY_WOW64_64KEY", 0),
        ) as key:
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            s = str(val).strip()
            if s:
                return s
    except Exception:
        pass
    return (platform.processor() or platform.machine() or "").strip()


def get_hwid() -> str:
    """获取当前设备的稳定机器码（进程内缓存）。"""
    global _CACHED_HWID
    if _CACHED_HWID is not None:
        return _CACHED_HWID

    parts = [
        _HWID_SALT,
        _read_machine_guid(),
        _read_system_volume_serial(),
        _read_cpu_id(),
    ]
    raw = "|".join(parts).encode("utf-8", errors="ignore")
    digest = hashlib.sha256(raw).hexdigest().upper()[:24]
    _CACHED_HWID = "-".join(digest[i:i + 4] for i in range(0, 24, 4))
    return _CACHED_HWID
