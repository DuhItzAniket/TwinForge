@echo off
REM ======================================================================
REM  TwinForge - Robotics Digital Twin Studio, by Aniket Kumar.
REM  Run from source. Double-click: opens the main menu without a console.
REM  With arguments it runs in this console and returns the exit code, e.g.
REM     TwinForge.bat --world lab --mode auto
REM     TwinForge.bat --smoke 20 --screenshot exports\smoke
REM     TwinForge.bat --studio            (TwinForge Studio, the configurator)
REM     TwinForge.bat --sensor-lab        (Sensor Lab)
REM     TwinForge.bat --legacy            (v1 classic viewer)
REM  Logs: %LOCALAPPDATA%\TwinForge\logs\hexapod_twin.log
REM ======================================================================
setlocal
set "HERE=%~dp0"
set "PY=%HERE%.venv\Scripts\python.exe"
set "PYW=%HERE%.venv\Scripts\pythonw.exe"
if not exist "%PY%" (
    echo [TwinForge] Python venv not found: "%PY%"
    echo             Create it and install requirements.txt first.
    pause
    exit /b 1
)
if "%~1"=="" (
    if exist "%PYW%" (
        start "TwinForge" /D "%HERE%" "%PYW%" -m hexapod_twin
        exit /b 0
    )
)
pushd "%HERE%"
"%PY%" -m hexapod_twin %*
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" (
    echo.
    echo [TwinForge] exited with code %RC%. Log: %LOCALAPPDATA%\TwinForge\logs\hexapod_twin.log
    if "%~1"=="" pause
)
endlocal & exit /b %RC%
