@echo off
setlocal
set "BRAIN_ROOT=C:\Program Files (x86)\brain"
set "PYTHONPATH=%BRAIN_ROOT%;%BRAIN_ROOT%\master"
cd /d "%BRAIN_ROOT%\master"
"%BRAIN_ROOT%\.venv\Scripts\python.exe" -X utf8 -u run.py >> "%BRAIN_ROOT%\.logs\master_managed.log" 2>&1
exit /b %errorlevel%
