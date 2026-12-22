@echo off
title GuitarVisionTab Studio
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv virtual environment was not found.
    pause
    exit /b 1
)

echo [INFO] Starting GuitarVisionTab Server on http://127.0.0.1:8765 ...
set "PATH=%~dp0.venv\Scripts;%PATH%"
start "" http://127.0.0.1:8765
".venv\Scripts\python.exe" -m uvicorn backend.api.server:app --host 127.0.0.1 --port 8765
