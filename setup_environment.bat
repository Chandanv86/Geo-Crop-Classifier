@echo off
setlocal
cd /d "%~dp0"

echo =====================================================================
echo   WorldCereal India Platform - Automated Setup Script
echo =====================================================================
echo.

echo [1/3] Checking Python installation...
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in your PATH.
    echo Please install Python 3.10+ from https://www.python.org/
    pause
    exit /b 1
)

echo [2/3] Setting up Python Virtual Environment (.venv)...
if not exist ".venv\" (
    echo Creating virtual environment at .venv...
    python -m venv .venv
)

echo Activating .venv and installing backend dependencies...
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if exist "requirements.txt" (
    pip install -r requirements.txt
) else (
    echo [WARNING] requirements.txt not found!
)

echo.
echo [3/3] Setting up Frontend dependencies...
where npm >nul 2>nul
if %errorlevel% neq 0 (
    echo [WARNING] Node.js / npm not found in PATH.
    echo Frontend can still run from pre-built dist/ or install Node.js from https://nodejs.org/
) else (
    cd frontend
    echo Installing npm dependencies...
    call npm install
    echo Building production bundle...
    call npm run build
    cd ..
)

echo.
echo =====================================================================
echo   Setup Complete!
echo   - Run backend:   Double-click run_backend.bat
echo   - Run frontend:  Double-click run_frontend.bat
echo =====================================================================
echo.
pause
