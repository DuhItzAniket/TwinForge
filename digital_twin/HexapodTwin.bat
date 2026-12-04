@echo off
REM Compatibility shim: the app is now called TwinForge. Use TwinForge.bat.
call "%~dp0TwinForge.bat" %*
exit /b %ERRORLEVEL%
