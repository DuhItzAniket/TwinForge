@echo off
REM ==================================================================
REM  TwinForge Studio (configurator / calibration / launch), by Aniket Kumar
REM  Double-click to start. Extra arguments are passed through, e.g.
REM    run_studio.bat --config configs\octopod_example.json
REM    run_studio.bat --smoke
REM ==================================================================
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [TwinForge Studio] Python venv not found: "%PY%"
  echo          Create it with:  py -3.11 -m venv .venv  and  .venv\Scripts\pip install -r requirements.txt
  pause
  exit /b 1
)
echo [TwinForge Studio] Starting TwinForge Studio ... (this console shows log messages; keep it open)
"%PY%" -m hexapod_twin.studio.app %*
set ERR=%ERRORLEVEL%
if not "%ERR%"=="0" (
  echo.
  echo [TwinForge Studio] exited with code %ERR%
  pause
)
endlocal & exit /b %ERR%
