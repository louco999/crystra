; Inno Setup 6 installer script for Crystra Desktop Workbench (Windows x64)
; Produces Crystra-0.2.0-Windows-x64-Setup.exe (zero command-line / zero Python required)

#define MyAppName "Crystra"
#ifndef MyAppVersion
  #define MyAppVersion "0.2.0"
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
AppId={{8E7C4E91-9A2B-4D7F-A3C4-91D4C5B6A101}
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
OutputBaseFilename=Crystra-{#MyAppVersion}-Windows-x64-Setup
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
Root: HKA; Subkey: "Software\Classes\.inp"; ValueType: string; ValueName: ""; ValueData: "Crystra.InpFile"; Flags: uninsdeletevalue; Tasks: assoc_inp
Root: HKA; Subkey: "Software\Classes\Crystra.InpFile"; ValueType: string; ValueName: ""; ValueData: "Crystra Input File"; Flags: uninsdeletekey; Tasks: assoc_inp
Root: HKA; Subkey: "Software\Classes\Crystra.InpFile\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#MyAppExeName},0"; Tasks: assoc_inp
Root: HKA; Subkey: "Software\Classes\Crystra.InpFile\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" ""%1"""; Tasks: assoc_inp

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
