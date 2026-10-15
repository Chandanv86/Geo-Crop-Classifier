@echo off
cd /d "%~dp0"
echo =======================================================
echo Starting WorldCereal India Production Backend (FastAPI)
echo Docs available at: http://localhost:8000/docs
echo =======================================================
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
) else (
    where uvicorn >nul 2>nul
    if %errorlevel% equ 0 (
        uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
    ) else (
        echo [ERROR] Python environment with uvicorn not detected.
        echo Please run setup_environment.bat first to configure your environment.
    )
)
pause
