@echo off
cd /d "%~dp0services\worldcereal_service"
echo =======================================================
echo Starting the season crop model service (TempCNN) on :8004
echo Reads CDSE credentials from the repo .env
echo =======================================================
set ENVFILE=
if exist "%~dp0.env" set ENVFILE=--env-file "%~dp0.env"
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -m uvicorn app:app --host 0.0.0.0 --port 8004 %ENVFILE%
) else (
    echo [ERROR] .venv not found. Run setup_environment.bat first.
)
pause
