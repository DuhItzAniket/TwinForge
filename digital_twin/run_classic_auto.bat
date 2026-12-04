@echo off
REM ======================================================================
REM  TwinForge classic viewer - AUTONOMOUS run (MuJoCo simulation)
REM  Opens the 3-D viewer + the "Virtual Remote & Telemetry" window with the
REM  real robot (configs\hexapod_default.json) in the obstacle arena.
REM  The robot calibrates its IMU, auto-ARMs after ~2 s, stands up and
REM  starts AUTONOMOUS obstacle avoidance (MODE switch = AUTO).
REM  Close either window to quit. Extra arguments are passed through, e.g.
REM     (this file) --scenario flat
REM ======================================================================
setlocal
set "HERE=%~dp0"
set "PY=%HERE%.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [TwinForge] Python venv not found: "%PY%"
    echo              Create it and install requirements.txt first.
    pause
    exit /b 1
)
pushd "%HERE%"
"%PY%" -m hexapod_twin.sim_app --config "%HERE%configs\hexapod_default.json" --scenario arena --mode auto %*
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" (
    echo.
    echo [TwinForge] The classic viewer exited with code %RC%. See the messages above.
    pause
)
exit /b %RC%
