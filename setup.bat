@echo off
REM Bird Deterrent System - Quick Setup Script for Windows

echo ==========================================
echo 🦅 Bird Deterrent System Setup
echo ==========================================
echo.

REM Check Python version
echo Checking Python version...
python --version
echo ✓ Python detected
echo.

REM Create virtual environment
echo Creating virtual environment...
python -m venv venv
echo ✓ Virtual environment created
echo.

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat
echo ✓ Virtual environment activated
echo.

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip -q
echo ✓ pip upgraded
echo.

REM Install dependencies
echo Installing dependencies (this may take a few minutes)...
pip install -r requirements.txt -q
echo ✓ Dependencies installed
echo.

REM Create project directories
echo Creating project directories...
mkdir test_data\images 2>nul
mkdir test_data\audio 2>nul
mkdir test_data\videos 2>nul
mkdir sounds 2>nul
echo ✓ Directories created
echo.

REM Check ffmpeg
echo Checking ffmpeg installation...
where ffmpeg >nul 2>&1
if %errorlevel% == 0 (
    echo ✓ ffmpeg is installed
) else (
    echo ⚠ ffmpeg not found. Download from ffmpeg.org for video processing
)
echo.

echo ==========================================
echo ✅ Setup Complete!
echo ==========================================
echo.
echo Next steps:
echo   1. Activate environment: venv\Scripts\activate
echo   2. Run system: python bird_deterrent_system.py
echo   3. Add test files to test_data\ directories
echo.
echo For your first run:
echo   - Choose Option 1 to train the model
echo   - Or provide path to existing model
echo.

pause
