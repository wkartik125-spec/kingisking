@echo off
title EYES OF THE DEVIL - keep this window open while the app is running
cd /d "%~dp0"
set YOLO_OFFLINE=1
set YOLO_AUTOINSTALL=False

echo.
echo   ======================================================
echo      EYES OF THE DEVIL
echo      AI Aerial Object Detection and Tracking
echo   ======================================================
echo.

rem --- the environment must exist ---------------------------------------
if not exist ".venv\Scripts\python.exe" (
    echo   The Python environment is missing.
    echo.
    echo   Run SETUP_FIRST_TIME.bat once, in this same folder.
    echo   It creates .venv and installs everything. It needs internet
    echo   that one time only; after that the app runs fully offline.
    echo.
    pause
    exit /b 1
)

rem --- already running? just open the browser ---------------------------
netstat -ano | findstr /r /c:"127.0.0.1:8501 .*LISTENING" >nul
if %errorlevel%==0 (
    echo   The app is already running. Opening it in your browser...
    start "" "http://127.0.0.1:8501/"
    timeout /t 2 /nobreak >nul
    exit /b 0
)

echo   Starting... your browser will open in a few seconds.
echo   Keep this window open. Close it to stop the app.
echo.

rem --- open the browser once the server has had time to come up ---------
start "" /b cmd /c "timeout /t 8 /nobreak >nul & start "" http://127.0.0.1:8501/"

".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true

echo.
echo   The app has stopped.
pause
