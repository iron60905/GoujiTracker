; Inno Setup 6 安装包脚本 —— 桌面图像统计工具
; 由 build\build.py 自动调用，也可单独用 ISCC.exe 编译：
;   ISCC.exe /DAppVersion=1.0.0 /DSourceDir=..\dist\DesktopImageStatsTool_v1.0.0_standalone /DOutputDir=..\dist installer.iss

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\DesktopImageStatsTool_v1.0.0_standalone"
#endif
#ifndef OutputDir
  #define OutputDir "..\dist"
#endif

#define AppName "桌面图像统计工具"
#define AppStorageName "DesktopImageStatsTool"
#define AppExeName "桌面图像统计工具.exe"

[Setup]
AppId={{8E5F7B42-3C91-4B18-A2D6-7F1B9C04E612}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppName}
; 默认安装到当前用户目录，免 UAC 管理员弹窗；用户数据统一落在 %LOCALAPPDATA%\DesktopImageStatsTool
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\{#AppStorageName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
OutputDir={#OutputDir}
OutputBaseFilename={#AppStorageName}_Setup_v{#AppVersion}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\{#AppExeName}

[Languages]
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "附加任务:"; Flags: unchecked

[Files]
; 将 Nuitka standalone 目录全部打入安装目录（不含 .portable，运行时自动启用 %LOCALAPPDATA% 用户数据目录）
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "立即启动 {#AppName}"; Flags: nowait postinstall skipifsilent
