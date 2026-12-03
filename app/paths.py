"""项目路径常量：统一区分只读内置资源目录与可写用户数据目录。

运行形态兼容：
  1. 源码开发模式：RESOURCE_ROOT == DATA_ROOT == 仓库根目录（与历史行为完全一致）。
  2. 免安装绿色版（exe 同级存在 .portable 标记文件）：DATA_ROOT == exe 所在目录。
  3. 标准安装版（安装到 Program Files 等只读目录）：
       - RESOURCE_ROOT：exe 所在目录（或 PyInstaller 的 sys._MEIPASS），存放 models/templates/profiles/assets/默认 config.json
       - DATA_ROOT：%LOCALAPPDATA%/DesktopImageStatsTool，存放用户 config.json、logs/、recordings/、license.dat
"""
import os
import sys

APP_NAME = "桌面图像统计工具"
APP_STORAGE_NAME = "DesktopImageStatsTool"
APP_VERSION = "1.0.0"

# 兼容 Nuitka（__compiled__）与 PyInstaller（sys.frozen / sys._MEIPASS）
IS_NUITKA = "__compiled__" in globals()
IS_FROZEN = bool(getattr(sys, "frozen", False) or IS_NUITKA)

APP_DIR = os.path.dirname(os.path.abspath(__file__))

if IS_FROZEN:
    EXE_DIR = os.path.dirname(os.path.abspath(sys.executable))
    RESOURCE_ROOT = getattr(sys, "_MEIPASS", EXE_DIR)
    IS_PORTABLE = os.path.exists(os.path.join(EXE_DIR, ".portable"))
    if IS_PORTABLE:
        DATA_ROOT = EXE_DIR
    else:
        _base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        DATA_ROOT = os.path.join(_base, APP_STORAGE_NAME)
else:
    EXE_DIR = os.path.dirname(APP_DIR)
    RESOURCE_ROOT = EXE_DIR
    DATA_ROOT = EXE_DIR
    IS_PORTABLE = True

# 向后兼容别名：历史模块引用的 PROJECT_ROOT 指向只读资源根
PROJECT_ROOT = RESOURCE_ROOT

# 只读内置资源路径
BUNDLED_CONFIG_PATH = os.path.join(RESOURCE_ROOT, "config.json")
TEMPLATE_DIR = os.path.join(RESOURCE_ROOT, "templates")
MODELS_DIR = os.path.join(RESOURCE_ROOT, "models")
PROFILES_DIR = os.path.join(RESOURCE_ROOT, "profiles")

_assets_candidate = os.path.join(RESOURCE_ROOT, "app", "assets")
ASSETS_DIR = _assets_candidate if os.path.isdir(_assets_candidate) else os.path.join(APP_DIR, "assets")
SEAT_ICONS_DIR = os.path.join(ASSETS_DIR, "seat_icons", "png32")

# 可写用户数据路径
CONFIG_PATH = os.path.join(DATA_ROOT, "config.json")
LOG_DIR = os.path.join(DATA_ROOT, "logs")
RECORDINGS_DIR = os.path.join(DATA_ROOT, "recordings")
LICENSE_FILE_PATH = os.path.join(DATA_ROOT, "license.dat")
