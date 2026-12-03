"""一键构建脚本：使用 Nuitka 将项目编译为原生机器码，并产出免安装绿色 ZIP 与 Inno Setup 安装包。

用法（在项目根目录执行）：
  .venv\\Scripts\\python.exe build\\build.py                 # 默认：Nuitka 编译 + 仅打包 balanced 模型 + 输出绿色 ZIP（若已装 Inno Setup 则同时出安装 EXE）
  .venv\\Scripts\\python.exe build\\build.py --models all    # 包含 models/ 下全部 .onnx
  .venv\\Scripts\\python.exe build\\build.py --console       # 保留控制台黑框（便于排查打包后运行问题）
  .venv\\Scripts\\python.exe build\\build.py --clean         # 构建前清空 dist/

首次打包前安装 Nuitka：
  .venv\\Scripts\\pip.exe install nuitka ordered-set zstandard
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.paths import APP_NAME, APP_STORAGE_NAME, APP_VERSION  # noqa: E402
from app.license import (  # noqa: E402
    LICENSE_API_BASE,
    LICENSE_MODE,
    get_effective_public_key_pem,
)


def _preflight_license_check(allow_disabled: bool) -> None:
    """发布前安全自检：防止忘开卡密开关、使用明文 HTTP、公钥格式错误或漏装 cryptography。"""
    errors: list[str] = []
    if not allow_disabled:
        if LICENSE_MODE != "remote":
            errors.append(
                f"app/license/__init__.py 中 LICENSE_MODE 当前为 {LICENSE_MODE!r}，正式发布必须为 'remote'。"
            )
        if not LICENSE_API_BASE or not LICENSE_API_BASE.lower().startswith("https://"):
            errors.append(
                f"app/license/__init__.py 中 LICENSE_API_BASE 当前为 {LICENSE_API_BASE!r}，正式发布必须配置 https:// 域名。"
            )
    pub_pem = get_effective_public_key_pem()
    if not pub_pem:
        errors.append("未检测到有效的 Ed25519 公钥配置。")
    else:
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
            from cryptography.hazmat.primitives.serialization import load_pem_public_key
            key = load_pem_public_key(pub_pem.encode("utf-8"))
            if not isinstance(key, Ed25519PublicKey):
                errors.append(f"内置公钥类型错误：{type(key).__name__}（必须为 Ed25519PublicKey）。")
        except ImportError:
            errors.append("当前打包环境未安装 cryptography，无法进行 Ed25519 验签（请执行 pip install cryptography）。")
        except Exception as e:
            errors.append(f"内置 Ed25519 公钥解析失败：{e}")

    if errors:
        print("[构建中止] 卡密发布前安全自检未通过：")
        for idx, msg in enumerate(errors, 1):
            print(f"  {idx}. {msg}")
        print("  （如仅做内部无验证测试包，请显式传入 --allow-disabled-license）")
        sys.exit(1)
    print("[自检] 卡密与 Ed25519 公钥配置校验通过")


def _check_nuitka() -> bool:
    try:
        res = subprocess.run(
            [sys.executable, "-m", "nuitka", "--version"],
            capture_output=True,
            text=True,
        )
        return res.returncode == 0
    except Exception:
        return False


def _find_iscc() -> str | None:
    which = shutil.which("iscc") or shutil.which("ISCC")
    if which:
        return which
    candidates = [
        r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        r"C:\Program Files\Inno Setup 6\ISCC.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _collect_models(mode: str) -> list[Path]:
    models_dir = ROOT / "models"
    if not models_dir.is_dir():
        return []
    if mode == "all":
        return sorted(models_dir.glob("*.onnx"))
    # 默认仅打包 config.json 实际使用的 balanced 模型（省 ~24MB）
    preferred = models_dir / "pool16_balanced.onnx"
    if preferred.is_file():
        return [preferred]
    return sorted(models_dir.glob("*.onnx"))[:1]


def _build_nuitka(version: str, models_mode: str, console: bool, dist_dir: Path) -> Path:
    out_dir = dist_dir / "nuitka_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Nuitka 生成的 build_definitions.h 为无 BOM UTF-8，中文 Windows(CP936) 下 MSVC cl.exe
    # 会把非 ASCII 宏字符串误解析导致 C2001；编译阶段统一用 ASCII 名称，编译后再重命名为中文 EXE。
    ascii_exe_name = f"{APP_STORAGE_NAME}.exe"
    final_exe_name = f"{APP_NAME}.exe"
    cmd = [
        sys.executable, "-m", "nuitka",
        "--standalone",
        "--follow-imports",
        "--include-package=app",
        "--enable-plugin=tk-inter",
        "--enable-plugin=numpy",
        "--include-windows-runtime-dlls=yes",
        "--assume-yes-for-downloads",
        f"--output-dir={out_dir}",
        f"--output-filename={ascii_exe_name}",
        f"--product-name={APP_STORAGE_NAME}",
        f"--file-version={version}.0",
        f"--product-version={version}.0",
        "--nofollow-import-to=pytest,unittest,matplotlib,scipy,IPython,setuptools,pip",
        "--include-data-dir=templates=templates",
        "--include-data-dir=profiles=profiles",
        "--include-data-dir=app/assets=app/assets",
        "--include-data-files=config.json=config.json",
    ]

    if console:
        cmd.append("--windows-console-mode=force")
    else:
        cmd.append("--windows-console-mode=disable")

    icon_path = ROOT / "build" / "app.ico"
    if icon_path.is_file():
        cmd.append(f"--windows-icon-from-ico={icon_path}")

    models = _collect_models(models_mode)
    for m in models:
        rel = m.relative_to(ROOT).as_posix()
        cmd.append(f"--include-data-files={rel}={rel}")

    cmd.append("main.py")

    print("[构建] 开始 Nuitka 原生编译（首次可能自动下载 MinGW64，约需 3~8 分钟）...")
    print("[构建] 命令:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    standalone_dir = out_dir / "main.dist"
    if not standalone_dir.is_dir():
        raise RuntimeError(f"未找到 Nuitka 产物目录：{standalone_dir}")

    # 复制一份整洁命名的产物目录供安装脚本与 ZIP 共用，并将主程序重命名为中文 EXE
    target_dir = dist_dir / f"{APP_STORAGE_NAME}_v{version}_standalone"
    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.copytree(standalone_dir, target_dir)
    built_exe = target_dir / ascii_exe_name
    renamed_exe = target_dir / final_exe_name
    if built_exe.is_file() and built_exe != renamed_exe:
        built_exe.rename(renamed_exe)
    print(f"[构建] 原生编译完成 -> {target_dir}")
    return target_dir


def _pack_portable_zip(standalone_dir: Path, version: str, dist_dir: Path) -> Path:
    zip_path = dist_dir / f"{APP_STORAGE_NAME}_v{version}_portable.zip"
    if zip_path.exists():
        zip_path.unlink()

    root_folder = f"{APP_NAME}_v{version}"
    print(f"[打包] 正在生成免安装绿色版 ZIP -> {zip_path.name}")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # 写入 .portable 标记文件：运行后 config.json / logs / license.dat 保存在绿色目录内
        zf.writestr(f"{root_folder}/.portable", "portable mode marker\n")
        for path in sorted(standalone_dir.rglob("*")):
            if path.is_file():
                arcname = f"{root_folder}/{path.relative_to(standalone_dir).as_posix()}"
                zf.write(path, arcname)

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[打包] 绿色版 ZIP 已生成：{zip_path}（{size_mb:.1f} MB）")
    return zip_path


def _build_installer(standalone_dir: Path, version: str, dist_dir: Path) -> Path | None:
    iscc = _find_iscc()
    iss_file = ROOT / "build" / "installer.iss"
    if not iss_file.is_file():
        print(f"[安装包] 未找到 {iss_file}，跳过安装版生成")
        return None
    if not iscc:
        print("[安装包] 本机未检测到 Inno Setup (ISCC.exe)，已跳过 Setup.exe 生成。")
        print("         如需生成可安装版 EXE，请安装 Inno Setup 6（https://jrsoftware.org/isinfo.php）后重新运行本脚本。")
        return None

    cmd = [
        iscc,
        f"/DAppVersion={version}",
        f"/DSourceDir={standalone_dir}",
        f"/DOutputDir={dist_dir}",
        str(iss_file),
    ]
    print(f"[安装包] 使用 Inno Setup 生成安装程序...")
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    setup_exe = dist_dir / f"{APP_STORAGE_NAME}_Setup_v{version}.exe"
    if setup_exe.is_file():
        size_mb = setup_exe.stat().st_size / (1024 * 1024)
        print(f"[安装包] 安装版 EXE 已生成：{setup_exe}（{size_mb:.1f} MB）")
        return setup_exe
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="桌面图像统计工具 Nuitka 一键打包脚本")
    parser.add_argument("--version", default=APP_VERSION, help=f"发布版本号（默认 {APP_VERSION}）")
    parser.add_argument("--models", choices=("balanced", "all"), default="balanced",
                        help="打包的 ONNX 模型范围（默认 balanced 省 24MB）")
    parser.add_argument("--console", action="store_true", help="保留控制台窗口（调试打包问题用）")
    parser.add_argument("--no-zip", action="store_true", help="跳过绿色版 ZIP 打包")
    parser.add_argument("--no-installer", action="store_true", help="跳过 Inno Setup 安装版生成")
    parser.add_argument("--clean", action="store_true", help="构建前清空 dist/ 目录")
    parser.add_argument("--allow-disabled-license", action="store_true",
                        help="仅内部测试用：允许在未启用 remote/HTTPS 卡密时继续打包")
    args = parser.parse_args()

    _preflight_license_check(allow_disabled=args.allow_disabled_license)

    if not _check_nuitka():
        print("[错误] 当前 Python 环境尚未安装 Nuitka。")
        print("       请先执行：")
        print(f"       {sys.executable} -m pip install nuitka ordered-set zstandard")
        sys.exit(1)

    dist_dir = ROOT / "dist"
    if args.clean and dist_dir.exists():
        shutil.rmtree(dist_dir)
    dist_dir.mkdir(parents=True, exist_ok=True)

    standalone_dir = _build_nuitka(args.version, args.models, args.console, dist_dir)
    if not args.no_zip:
        _pack_portable_zip(standalone_dir, args.version, dist_dir)
    if not args.no_installer:
        _build_installer(standalone_dir, args.version, dist_dir)

    print("\n[完成] 打包流程结束，产物目录：", dist_dir)


if __name__ == "__main__":
    main()
