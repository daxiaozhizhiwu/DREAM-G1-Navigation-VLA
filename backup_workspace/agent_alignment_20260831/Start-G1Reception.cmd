@echo off
setlocal
set "BRAIN_ROOT=C:\Program Files (x86)\brain"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%BRAIN_ROOT%\tools\Start-G1Reception.ps1"
exit /b %errorlevel%
