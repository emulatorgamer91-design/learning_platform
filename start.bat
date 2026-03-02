@echo off
chcp 65001 >nul
echo ============================================
echo   Video Learning Platform
echo ============================================
echo.

cd /d "%~dp0"

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    pause
    exit /b 1
)

echo Starting Video Learning Platform...
echo.

python start.py

pause
