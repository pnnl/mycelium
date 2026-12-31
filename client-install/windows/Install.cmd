@echo off
rem Double-click launcher for the Mycelium client installer.
rem Runs install.ps1 beside it with execution policy bypassed for this one
rem process only, so Windows' default script policy does not block it.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
echo.
pause
