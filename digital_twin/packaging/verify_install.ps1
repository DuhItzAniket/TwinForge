<#
.SYNOPSIS
  Removes the previous "Hexapod Twin" build, silently installs TwinForge for the current user
  and verifies the installation end to end.

  powershell -ExecutionPolicy Bypass -File packaging\verify_install.ps1 [-Setup <path>] [-OutDir <dir>]
                                                                       [-OutdoorWorld grassland] [-SkipInstall]

  Checks (all must PASS, exit code 0):
    * old product: %LOCALAPPDATA%\Programs\HexapodTwin\unins000.exe /VERYSILENT /SUPPRESSMSGBOXES,
      then its folder, desktop and Start-menu shortcuts are gone;
    * installer exit code, install folder, TwinForge.exe version resource (product TwinForge,
      company Aniket Kumar);
    * shortcuts: desktop "TwinForge", Start menu "TwinForge", "TwinForge Studio" (--studio),
      "TwinForge Sensor Lab" (--sensor-lab), "Uninstall TwinForge";
    * installed-exe smoke runs: lab AUTO 15 s, <outdoor> MANUAL --script drive 20 s,
      failure scenario (lab --script failure), Sensor Lab (shortcut target + args + --smoke),
      Studio (shortcut target + args + --smoke);
    * every 3D run used the Filament backend with no fallback;
    * logs were written to %LOCALAPPDATA%\TwinForge\logs (and not to the old HexapodTwin folder).
  Writes verify_install.json to -OutDir.
#>
param(
    [string]$Setup = (Join-Path $PSScriptRoot "..\..\installer\TwinForge_Setup_1.0.0.exe"),
    [string]$OutDir = (Join-Path $PSScriptRoot "..\build\verify_install"),
    [string]$OutdoorWorld = "grassland",
    [switch]$SkipInstall
)
$ErrorActionPreference = "Stop"
$res = [ordered]@{ ok = $false; checks = [ordered]@{} }
New-Item -ItemType Directory -Force $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path
function Check($name, $ok, $detail) {
    $res.checks[$name] = [ordered]@{ ok = [bool]$ok; detail = "$detail" }
    $c = if ($ok) { "Green" } else { "Red" }
    Write-Host ("[{0}] {1}: {2}" -f ($(if ($ok) { "PASS" } else { "FAIL" }), $name, $detail)) -ForegroundColor $c
}

$programs = [Environment]::GetFolderPath("Programs")
$desktop = [Environment]::GetFolderPath("Desktop")
$sh = New-Object -ComObject WScript.Shell

# ------------------------------------------------------------ 1. remove the old "Hexapod Twin"
$oldApp = Join-Path $env:LOCALAPPDATA "Programs\HexapodTwin"
$oldUninst = Join-Path $oldApp "unins000.exe"
if (Test-Path $oldUninst) {
    $p = Start-Process -FilePath $oldUninst -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART" -Wait -PassThru
    # the Inno uninstaller hands over to a temp copy; wait until it has removed itself
    for ($i = 0; $i -lt 60 -and (Test-Path $oldUninst); $i++) { Start-Sleep -Milliseconds 500 }
    Check "old_uninstall" (-not (Test-Path $oldUninst)) "unins000.exe /VERYSILENT exit $($p.ExitCode)"
} else {
    Check "old_uninstall" $true "not installed ($oldUninst absent)"
}
$oldLinks = @((Join-Path $desktop "Hexapod Twin.lnk"), (Join-Path $programs "Hexapod Twin"),
              (Join-Path $programs "Hexapod Twin.lnk"))
$left = @($oldLinks | Where-Object { Test-Path $_ })
Check "old_shortcuts_gone" ($left.Count -eq 0) $(if ($left.Count) { "still present: $($left -join ', ')" } else { "desktop + Start menu clean" })
$oldExe = Join-Path $oldApp "HexapodTwin.exe"
Check "old_exe_gone" (-not (Test-Path $oldExe)) $(if (Test-Path $oldApp) { "folder left: $((Get-ChildItem $oldApp -Recurse -File | Measure-Object).Count) files" } else { "folder removed" })

# ------------------------------------------------------------ 2. install TwinForge
$app = Join-Path $env:LOCALAPPDATA "Programs\TwinForge"
$exe = Join-Path $app "TwinForge.exe"
if (-not $SkipInstall) {
    $setupItem = Get-Item $Setup
    $t = Get-Date
    $p = Start-Process -FilePath $setupItem.FullName -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/CURRENTUSER", "/NORESTART", "/LOG=`"$OutDir\setup.log`"" -Wait -PassThru
    Check "installer_exit" ($p.ExitCode -eq 0) ("{0}: exit {1} in {2:N0} s, setup {3:N0} MB" -f $setupItem.Name, $p.ExitCode, ((Get-Date) - $t).TotalSeconds, ($setupItem.Length / 1MB))
}
Check "installed_exe" (Test-Path $exe) $exe
$size = (Get-ChildItem -Recurse $app | Measure-Object -Property Length -Sum).Sum / 1MB
$res.install_mb = [math]::Round($size, 0)
$vi = (Get-Item $exe).VersionInfo
Check "version_info" (($vi.ProductName -eq "TwinForge") -and ($vi.CompanyName -eq "Aniket Kumar")) `
      ("product '{0}', company '{1}', version {2}, '{3}', '{4}'" -f $vi.ProductName, $vi.CompanyName, $vi.ProductVersion, $vi.FileDescription, $vi.LegalCopyright)

# ------------------------------------------------------------ 3. shortcuts
$startMenu = Join-Path $programs "TwinForge"
$links = [ordered]@{
    desktop         = @{ path = (Join-Path $desktop "TwinForge.lnk"); args = "" }
    start_app       = @{ path = (Join-Path $startMenu "TwinForge.lnk"); args = "" }
    start_studio    = @{ path = (Join-Path $startMenu "TwinForge Studio.lnk"); args = "--studio" }
    start_sensorlab = @{ path = (Join-Path $startMenu "TwinForge Sensor Lab.lnk"); args = "--sensor-lab" }
    start_uninstall = @{ path = (Join-Path $startMenu "Uninstall TwinForge.lnk"); args = $null }
}
$lnk = @{}
foreach ($k in $links.Keys) {
    $lp = $links[$k].path
    if (Test-Path $lp) {
        $l = $sh.CreateShortcut($lp)
        $ok = $true
        if ($null -ne $links[$k].args) { $ok = ($l.TargetPath -ieq $exe) -and ($l.Arguments -eq $links[$k].args) }
        Check "shortcut_$k" $ok ("{0} -> {1} {2}" -f $lp, $l.TargetPath, $l.Arguments)
        $lnk[$k] = $l
    } else { Check "shortcut_$k" $false "missing: $lp" }
}

# ------------------------------------------------------------ 4. smoke runs of the installed exe
$logDir = Join-Path $env:LOCALAPPDATA "TwinForge\logs"
$oldLog = Join-Path $env:LOCALAPPDATA "HexapodTwin\logs\hexapod_twin.log"
$oldLogTime = if (Test-Path $oldLog) { (Get-Item $oldLog).LastWriteTime } else { $null }
$tStart = Get-Date
$res.runs = [ordered]@{}

function Smoke($name, [string[]]$argv, [scriptblock]$extra) {
    $d = Join-Path $OutDir $name
    if (Test-Path $d) { Remove-Item -Recurse -Force $d }
    New-Item -ItemType Directory -Force $d | Out-Null
    $t0 = Get-Date
    $pp = Start-Process -FilePath $exe -ArgumentList ($argv + @("--screenshot", "`"$d`"")) -WorkingDirectory $app -Wait -PassThru
    $secs = ((Get-Date) - $t0).TotalSeconds
    $js = Join-Path $d "app_smoke.json"
    $detail = "exit $($pp.ExitCode), $([int]$secs) s"
    $ok = $pp.ExitCode -eq 0
    if (Test-Path $js) {
        $j = Get-Content $js -Raw | ConvertFrom-Json
        $r = $j.sim.renderer
        $detail += ", ok=$($j.ok), backend=$($r.backend), fallback=$($r.fallback_reason), fps p50/p5=$($j.sim.fps_p50)/$($j.sim.fps_p5), rtf=$($j.sim.rtf)"
        $ok = $ok -and $j.ok -and ($r.backend -eq "filament") -and ($null -eq $r.fallback_reason)
        if ($extra) { $x = & $extra $j; $ok = $ok -and $x[0]; $detail += $x[1] }
        $res.runs[$name] = $j.sim
    } else { $ok = $false; $detail += ", no app_smoke.json" }
    Check $name $ok $detail
}
Smoke "smoke_lab_auto" @("--smoke", "15", "--world", "lab", "--mode", "auto", "--windowed", "--size", "1920x1080", "--no-sound")
Smoke "smoke_${OutdoorWorld}_manual_drive" @("--smoke", "20", "--world", $OutdoorWorld, "--mode", "manual", "--script", "drive", "--windowed", "--size", "1920x1080", "--no-sound")
Smoke "smoke_lab_failure" @("--smoke", "30", "--world", "lab", "--mode", "auto", "--script", "failure", "--windowed", "--size", "1920x1080", "--no-sound") {
    param($j)
    # the simulator writes failure_reached into smoke_summary.json (app_smoke.json keeps a subset)
    $fr = $null
    $ss = Join-Path $OutDir "smoke_lab_failure\smoke_summary.json"
    if (Test-Path $ss) { $fr = (Get-Content $ss -Raw | ConvertFrom-Json).failure_reached }
    if ($null -eq $fr) { $fr = $j.sim.failure_reached }
    , @([bool]$fr, ", failure_reached=$fr")
}

function ShortcutSmoke($name, $l, [string]$more, [string]$marker) {
    if (-not $l) { Check $name $false "shortcut missing"; return }
    $sargs = ($l.Arguments + " " + $more).Trim()
    $out = Join-Path $OutDir "$name.txt"
    $t0 = Get-Date
    $pp = Start-Process -FilePath $l.TargetPath -ArgumentList $sargs -WorkingDirectory $l.WorkingDirectory `
          -Wait -PassThru -RedirectStandardOutput $out -RedirectStandardError (Join-Path $OutDir "$name.err.txt")
    $txt = if (Test-Path $out) { Get-Content $out -Raw } else { "" }
    $detail = "'{0}' {1} -> exit {2} in {3:N0} s" -f $l.TargetPath, $sargs, $pp.ExitCode, ((Get-Date) - $t0).TotalSeconds
    $ok = $pp.ExitCode -eq 0
    if ($marker) {
        $line = ($txt -split "`n" | Where-Object { $_ -like "$marker*" } | Select-Object -Last 1)
        if ($line) {
            $j = $line.Substring($marker.Length).Trim() | ConvertFrom-Json
            $ok = $ok -and ($j.view_backend -eq "filament") -and (-not ($j.errors.PSObject.Properties | Measure-Object).Count)
            $detail += ", world=$($j.world), view=$($j.view_backend), vision=$($j.vision_backend), fps=$($j.fps), frames=$($j.frames), shots=$(@($j.screenshots).Count)"
            $res.runs[$name] = $j
        } else { $ok = $false; $detail += ", no $marker line" }
    } else {
        $ok = $ok -and ($txt -match '"ok": true')
    }
    Check $name $ok $detail
}
$labShots = Join-Path $OutDir "sensor_lab"
if (Test-Path $labShots) { Remove-Item -Recurse -Force $labShots }
ShortcutSmoke "sensor_lab_from_shortcut" $lnk["start_sensorlab"] "--world lab --mode auto --smoke 12 --screenshot `"$labShots`"" "SENSOR_LAB_SMOKE "
ShortcutSmoke "studio_from_shortcut" $lnk["start_studio"] "--smoke" $null

# ------------------------------------------------------------ 5. logs
$log = Join-Path $logDir "hexapod_twin.log"
$fresh = (Test-Path $log) -and ((Get-Item $log).LastWriteTime -ge $tStart)
Check "logs_in_twinforge" $fresh ("{0} (updated {1})" -f $log, $(if (Test-Path $log) { (Get-Item $log).LastWriteTime } else { "missing" }))
$oldTouched = (Test-Path $oldLog) -and ($null -ne $oldLogTime) -and ((Get-Item $oldLog).LastWriteTime -gt $oldLogTime)
$oldTouched = $oldTouched -or ((Test-Path $oldLog) -and ($null -eq $oldLogTime))
Check "no_logs_in_old_folder" (-not $oldTouched) "%LOCALAPPDATA%\HexapodTwin\logs untouched by these runs"

$res.ok = -not ($res.checks.Values | Where-Object { -not $_.ok })
$res | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8 (Join-Path $OutDir "verify_install.json")
Write-Host ("install size {0} MB; all ok = {1}" -f $res.install_mb, $res.ok)
if ($res.ok) { exit 0 } else { exit 1 }
