@echo off
cd /d "%~dp0frontend"
echo =======================================================
echo Starting WorldCereal India Frontend (Vite)
echo App available at: http://localhost:5173
echo =======================================================
if not exist "node_modules\" (
    echo [INFO] node_modules not detected. Installing dependencies...
    call npm install
)
npm run dev
pause
