@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [M33] Tao moi truong .venv theo docs\TRAIN_V6.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -B scripts\launch_demo.py
if errorlevel 1 pause
