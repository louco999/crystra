; Inno Setup 6 installer script for Crystra Desktop Workbench (Windows x64)
; Supports both Classic (`Crystra-0.3.0-...`) and AI Edition (`/DMyEdition=AI` -> `Crystra-AI-0.3.0-...`)
; Side-by-side installable via distinct AppId, install directory, and Start Menu group.

#ifndef MyEdition
  #define MyEdition "AI"
#endif
#if MyEdition == "AI"
  #define MyAppName "Crystra AI"
  #define MyAppId "{{4A9B3F22-6D1C-4E81-9F53-C8A1B7E20301}"
  #define MyBasePrefix "Crystra-AI"
  #define MyProgId "CrystraAI.InpFile"
#else
  #define MyAppName "Crystra"
  #define MyAppId "{{8E7C4E91-9A2B-4D7F-A3C4-91D4C5B6A101}"
  #define MyBasePrefix "Crystra"
  #define MyProgId "Crystra.InpFile"
#endif
#ifndef MyAppVersion
  #define MyAppVersion "0.3.0"
#endif
#define MyAppPublisher "Crystra Project"
#define MyAppURL "https://github.com/louco999/crystra"
#define MyAppExeName "Crystra.exe"
#ifndef SourceDistDir
  #define SourceDistDir "..\..\dist\Crystra"
#endif
#ifndef OutputInstallerDir
  #define OutputInstallerDir "..\..\dist_installer"
#endif

[Setup]
AppId={#MyAppId}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
LicenseFile=..\..\LICENSE
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputInstallerDir}
OutputBaseFilename={#MyBasePrefix}-{#MyAppVersion}-Windows-x64-Setup
SetupIconFile=crystra_icon.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ChangesAssociations=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "assoc_inp"; Description: "Associate .inp crystallographic input files with Crystra"; GroupDescription: "File Associations:"

[Files]
Source: "{#SourceDistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Comment: "Launch Crystra Crystallographic Refinement Workbench"
Name: "{group}\Bundled Examples"; Filename: "{app}\_internal\examples"
Name: "{group}\User Manual (Markdown)"; Filename: "{app}\_internal\docs\USER_MANUAL.md"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon; Comment: "Launch Crystra"

[Registry]
; Per-user / per-machine .inp file association (uses HKA so it works cleanly with non-admin installs)
Root: HKA; Subkey: "Software\Classes\.inp"; ValueType: string; ValueName: ""; ValueData: "{#MyProgId}"; Flags: uninsdeletevalue; Tasks: assoc_inp
Root: HKA; Subkey: "Software\Classes\{#MyProgId}"; ValueType: string; ValueName: ""; ValueData: "{#MyAppName} Input File"; Flags: uninsdeletekey; Tasks: assoc_inp
Root: HKA; Subkey: "Software\Classes\{#MyProgId}\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#MyAppExeName},0"; Tasks: assoc_inp
Root: HKA; Subkey: "Software\Classes\{#MyProgId}\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" ""%1"""; Tasks: assoc_inp

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
