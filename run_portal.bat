@echo off
title Random Forest Healthcare Classifier // Nothing OS UI v2.0
echo ============================================================
echo   RANDOM FOREST CLASSIFICATION ENGINE [NOTHING OS v2.0]
echo ============================================================
echo [1/3] Checking Python environment...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH.
    pause
    exit /b 1
)

echo [2/3] Installing required packages...
pip install -r requirements.txt --quiet

echo [3/3] Starting local Flask server on http://127.0.0.1:5000 ...
start "" http://127.0.0.1:5000
python app.py
pause
