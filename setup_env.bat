@echo off
chcp 65001 >nul

echo ============================================================
echo  Creating Conda environment: omnikernel (Python 3.10)
echo ============================================================
call conda create -n omnikernel python=3.10 -y
if errorlevel 1 (
    echo [ERROR] Failed to create conda environment.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Activating environment: omnikernel
echo ============================================================
call conda activate omnikernel
if errorlevel 1 (
    echo [ERROR] Failed to activate conda environment.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Installing PyTorch (CUDA 12.1)
echo ============================================================
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 (
    echo [ERROR] Failed to install PyTorch.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Installing FastAPI, Uvicorn, Pydantic
echo ============================================================
pip install fastapi uvicorn pydantic
if errorlevel 1 (
    echo [ERROR] Failed to install FastAPI stack.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Installing Transformers, Accelerate, BitsAndBytes, Diffusers
echo ============================================================
pip install transformers accelerate bitsandbytes diffusers
if errorlevel 1 (
    echo [ERROR] Failed to install ML libraries.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  All packages installed successfully!
echo ============================================================
echo  Activate later with:  conda activate omnikernel
echo ============================================================
pause
