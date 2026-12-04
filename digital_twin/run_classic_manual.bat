@echo off
REM ======================================================================
REM  TwinForge classic viewer - MANUAL driving (MuJoCo simulation)
REM  Same as the autonomous classic viewer but the remote's MODE switch starts in MANUAL:
REM  drive with the virtual joysticks (mouse) or W/A/S/D + Q/E while the
REM  "Virtual Remote & Telemetry" window has keyboard focus.
REM ======================================================================
setlocal
set "HERE=%~dp0"
set "PY=%HERE%.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [TwinForge] Python venv not found: "%PY%"
    pause
    exit /b 1
)
pushd "%HERE%"
"%PY%" -m hexapod_twin.sim_app --config "%HERE%configs\hexapod_default.json" --scenario arena --mode manual %*
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" (
    echo.
    echo [TwinForge] The classic viewer exited with code %RC%. See the messages above.
    pause
)
exit /b %RC%
