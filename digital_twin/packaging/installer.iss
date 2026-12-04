; Inno Setup 6 script for TwinForge (per-user install, no admin rights).
;   "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" packaging\installer.iss
; Input : digital_twin\dist\TwinForge\  (packaging\build_exe.ps1)
; Output: ..\installer\TwinForge_Setup_1.0.0.exe   (C:\Users\...\Hexapod\installer)
; Silent install: TwinForge_Setup_1.0.0.exe /VERYSILENT /SUPPRESSMSGBOXES /CURRENTUSER /NORESTART
;
; The previous product name used per-user folder {localappdata}\Programs\HexapodTwin. If that
; older build is still installed, setup removes it silently first (see [Code]); user data is
; migrated by the app itself (%LOCALAPPDATA%\HexapodTwin -> %LOCALAPPDATA%\TwinForge, by copy).

#define AppName "TwinForge"
#define AppSubtitle "Robotics Digital Twin Studio"
#define AppVersion "1.0.0"
#define AppPublisher "Aniket Kumar"
#define AppExe "TwinForge.exe"
#define DistDir "..\dist\TwinForge"

[Setup]
AppId={{9C4E7B2D-3A61-4F0E-B8D5-71A2C6E94F3B}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppCopyright=Copyright (C) 2026 {#AppPublisher}
AppComments={#AppName}: {#AppSubtitle}. Design, simulate and validate robots before you build them.
VersionInfoVersion={#AppVersion}.0
VersionInfoCompany={#AppPublisher}
VersionInfoCopyright=Copyright (C) 2026 {#AppPublisher}
VersionInfoProductName={#AppName}
VersionInfoProductVersion={#AppVersion}
VersionInfoDescription={#AppName} Setup
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=commandline
DefaultDirName={localappdata}\Programs\TwinForge
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
DisableDirPage=auto
UsePreviousAppDir=yes
OutputDir=..\..\installer
OutputBaseFilename=TwinForge_Setup_{#AppVersion}
SetupIconFile=TwinForge.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
Compression=lzma2/max
SolidCompression=yes
LZMANumBlockThreads=4
LZMAUseSeparateProcess=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#DistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; a re-install replaces the bundled world cache and code completely
Type: filesandordirs; Name: "{app}\_internal"

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Comment: "{#AppName}: {#AppSubtitle}"
Name: "{group}\{#AppName} Studio"; Filename: "{app}\{#AppExe}"; Parameters: "--studio"; WorkingDir: "{app}"; Comment: "Robot configurator: geometry, actuators, power, sensors and validation"
Name: "{group}\{#AppName} Sensor Lab"; Filename: "{app}\{#AppExe}"; Parameters: "--sensor-lab"; WorkingDir: "{app}"; Comment: "Live sensor suite: cameras, depth, LiDAR, IMU, GPS and plugins (simulated)"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Tasks: desktopicon; Comment: "{#AppName}: {#AppSubtitle}"

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; files the app writes next to itself (Studio exports, __pycache__)
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\firmware"

[Code]
{ Remove the build that shipped under the previous product name, silently, before installing. }
procedure RemovePreviousProduct();
var
  Uninst: String;
  Code: Integer;
begin
  Uninst := ExpandConstant('{localappdata}\Programs\HexapodTwin\unins000.exe');
  if FileExists(Uninst) then
  begin
    Log('Removing the previous build: ' + Uninst);
    if not Exec(Uninst, '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART', '', SW_HIDE, ewWaitUntilTerminated, Code) then
      Log('previous uninstaller could not start: ' + SysErrorMessage(Code))
    else
      Log('previous uninstaller exit code ' + IntToStr(Code));
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then
    RemovePreviousProduct();
end;
