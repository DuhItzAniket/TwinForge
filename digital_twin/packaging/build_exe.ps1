<#
.SYNOPSIS
  Builds TwinForge end to end: world renders -> icon -> world cache -> PyInstaller exe -> smoke test -> installer.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1                 # exe + smoke + installer
  powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1 -RenderWorlds   # also re-render thumbnails/heroes
  powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1 -SkipSmoke -SkipInstaller

  Output: digital_twin\dist\TwinForge\TwinForge.exe
          ..\installer\TwinForge_Setup_1.0.0.exe   (Inno Setup 6, if ISCC.exe is found)
#>
param(
    [switch]$RenderWorlds,    # re-render world thumbnails + hero shots (scripts/render_worlds.py --all)
    [switch]$Icon,            # re-render the TwinForge logo, icon.png and both TwinForge.ico files
    [switch]$FreshCache,      # regenerate the staged world cache from scratch
    [switch]$SkipSmoke,
    [switch]$SkipInstaller
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot                     # digital_twin
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Stage = Join-Path $Root "build\world_cache_stage"
$Dist = Join-Path $Root "dist"
$App = Join-Path $Dist "TwinForge"
$Exe = Join-Path $App "TwinForge.exe"
Set-Location $Root

function Step($msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Cyan }
function Run([string]$exe, [string[]]$argv) {
    # native tools (PyInstaller) log to stderr: do not let PowerShell 5.1 turn that into a terminating error
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { & $exe @argv 2>&1 | ForEach-Object { "$_" } } finally { $ErrorActionPreference = $old }
    if ($LASTEXITCODE -ne 0) { throw "$exe $($argv -join ' ') failed with exit code $LASTEXITCODE" }
}
if (-not (Test-Path $Py)) { throw "venv python not found: $Py" }

if ($RenderWorlds) {
    Step "Rendering world thumbnails and hero shots (into the staged cache)"
    $env:HEXAPOD_TWIN_CACHE = $Stage
    Run $Py @("scripts\render_worlds.py", "--all")
    Remove-Item Env:\HEXAPOD_TWIN_CACHE
    Run $Py @("-c", "import sys; sys.path.insert(0,'.'); from hexapod_twin.app.menu import sync_heroes; print('heroes:', sync_heroes())")
}

if ($Icon -or -not (Test-Path (Join-Path $PSScriptRoot "TwinForge.ico"))) {
    Step "Rendering the TwinForge logo and icon"
    Run $Py @("-m", "hexapod_twin.app.logo")
}

Step "Warming the world cache (all registered worlds)"
$wargs = @("packaging\warm_cache.py", "--stage", $Stage)
if ($FreshCache) { $wargs += "--fresh" }
Run $Py $wargs

Step "PyInstaller (onedir, windowed)"
if (Test-Path $App) { Remove-Item -Recurse -Force $App }
$env:HEXAPOD_BUNDLE_CACHE = $Stage
Run $Py @("-m", "PyInstaller", "packaging\TwinForge.spec", "--noconfirm", "--clean",
          "--distpath", $Dist, "--workpath", (Join-Path $Root "build\pyinstaller"))
Remove-Item Env:\HEXAPOD_BUNDLE_CACHE

# firmware_export.FIRMWARE_DIR = <app>\firmware\HexapodMain (PROJECT_DIR.parent when frozen)
Step "Copying firmware templates next to the exe"
Copy-Item -Recurse -Force (Join-Path $Root "..\firmware") (Join-Path $App "firmware")
Copy-Item -Force (Join-Path $PSScriptRoot "LICENSE_NOTICE.txt") (Join-Path $App "LICENSE_NOTICE.txt") 

$size = (Get-ChildItem -Recurse $App | Measure-Object -Property Length -Sum).Sum / 1MB
Write-Host ("dist size: {0:N0} MB, exe: {1}" -f $size, $Exe)

if (-not $SkipSmoke) {
    Step "Smoke test of the frozen exe (lab, auto, 15 s)"
    $shots = Join-Path $Root "build\smoke_lab"
    if (Test-Path $shots) { Remove-Item -Recurse -Force $shots }
    $p = Start-Process -FilePath $Exe -ArgumentList @("--smoke", "15", "--world", "lab", "--mode", "auto",
                                                      "--windowed", "--size", "1600x900", "--screenshot", "`"$shots`"") -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "frozen smoke failed (exit $($p.ExitCode)); see $env:LOCALAPPDATA\TwinForge\logs" }
    $j = Get-Content (Join-Path $shots "app_smoke.json") -Raw | ConvertFrom-Json
    Write-Host ("smoke ok={0} backend={1} fps_p50={2}" -f $j.ok, $j.sim.renderer.backend, $j.sim.fps_p50)
}

if (-not $SkipInstaller) {
    $iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
              "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
              "$env:ProgramFiles\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($iscc) {
        Step "Inno Setup installer"
        Run $iscc @("/Q", (Join-Path $PSScriptRoot "installer.iss"))
        Get-Item (Join-Path $Root "..\installer\TwinForge_Setup_1.0.0.exe") | Format-List FullName, Length
    } else {
        Write-Warning ("Inno Setup 6 not found. Install it with: winget install -e --id JRSoftware.InnoSetup " +
                       "--silent --accept-package-agreements --accept-source-agreements --scope user")
    }
}
Write-Host "done."
