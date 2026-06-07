@echo off
echo ========================================================
echo       Skin Infection Diagnostic - First Time Setup
echo ========================================================
echo.
echo Checking for Python 3.12...
python3.12 --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [CRITICAL ERROR] Python 3.12 not found!
    pause
    exit /b
)

echo.
echo Creating an isolated Virtual Environment to fix Windows Path Limits...
python3.12 -m venv venv
call venv\Scripts\activate.bat

echo.
echo 1) Installing Fast Web Server packages...
python -m pip install fastapi uvicorn python-multipart Pillow
if %errorlevel% neq 0 (
    echo [ERROR] Web packages failed to install!
    pause
    exit /b
)

echo.
echo 2) Installing OpenCV...
python -m pip install opencv-python
if %errorlevel% neq 0 (
    echo [ERROR] OpenCV failed to install!
    pause
    exit /b
)

echo.
echo 3) Installing TensorFlow... THIS WILL TAKE A WHILE
python -m pip install tensorflow --default-timeout=2000 --no-cache-dir
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] TensorFlow failed to install!
    pause
    exit /b
)

echo.
echo ========================================================
echo       All Installations Successful!
echo       Starting the Application...
echo ========================================================
echo.
echo Keep this window open! 
echo Now, go back to your web browser and navigate to:
echo http://127.0.0.1:8000
echo.

python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload

pause
