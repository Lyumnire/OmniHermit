@echo off

echo ============================================================
echo  OmniHermit - Start Script
echo ============================================================
echo.

set "ROOT=%~dp0"
echo [INFO] Project root: %ROOT%
echo.

:: Check Python
echo [1/3] Checking Python...
python --version
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python and add it to PATH.
    pause
    exit /b 1
)
echo.

:: Start backend
echo [2/3] Starting backend on port 8087...
start "OmniHermit-Backend" cmd /k "cd /d "%ROOT%" && python server.py"

:: Wait for backend
echo [3/3] Waiting 5 seconds for backend to start...
timeout /t 5 /nobreak >nul

:: Start frontend
echo [4/3] Starting frontend on port 5173...
start "OmniHermit-Frontend" cmd /k "cd /d "%ROOT%desktop_app\frontend" && npm run dev"

echo.
echo ============================================================
echo  Done!
echo  - Backend: http://localhost:8087
echo  - Frontend: http://localhost:5173
echo ============================================================
echo.
echo  Close this window - services keep running.
echo  To stop: close the Backend/Frontend windows.
echo ============================================================
pause
