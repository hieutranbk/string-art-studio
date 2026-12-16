@echo off
rem StringArt Studio launcher (Windows): double-click to open the web UI in the browser.
rem First run creates .venv and installs the packages (needs internet, takes a few minutes).
rem Later runs reinstall only when pyproject.toml changed (scripts\ensure_env.py).
rem Extra arguments go to "stringart ui", e.g.:  run.bat --port 7861 --no-browser
setlocal
cd /d "%~dp0"
title StringArt Studio
set "PYTHONUTF8=1"
set "PY=%~dp0.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo == First run: creating .venv and installing packages ...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1" -User
    if errorlevel 1 goto fail
)
"%PY%" "%~dp0scripts\ensure_env.py" --extras ui
if errorlevel 1 goto fail

echo == Starting StringArt Studio. Keep this window open; close it or press Ctrl+C to stop.
"%PY%" -m stringart ui %*
if errorlevel 1 goto fail
exit /b 0

:fail
echo.
echo StringArt Studio stopped with an error: see the messages above. Help: docs\06-setup-windows.md
echo To rebuild the environment: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -User -Recreate
pause
exit /b 1
