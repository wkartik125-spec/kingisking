@echo off
cd /d "%~dp0"
echo ================================================
echo  EYES OF THE DEVIL - first-time setup
echo  (internet needed now, 10-20 minutes, do not close)
echo ================================================
python --version >nul 2>&1
if errorlevel 1 goto nopython
if exist .venv\Scripts\activate.bat goto haveenv
echo Creating the private Python environment...
python -m venv .venv
if errorlevel 1 goto envfail
:haveenv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 goto installfail
python -c "import torch; print('GPU available:', torch.cuda.is_available())"
echo.
echo Setup finished. Next: double-click START_APP.bat
pause
exit /b 0
:nopython
echo [ERROR] Python was not found.
echo Install Python 3.12 from python.org and TICK "Add python.exe to PATH", then run this file again.
pause
exit /b 1
:envfail
echo [ERROR] Could not create the .venv folder. Delete the .venv folder if it exists, then try again.
pause
exit /b 1
:installfail
echo [ERROR] Installing libraries failed. Check the internet connection and that Python is 3.10-3.12, then run this file again.
pause
exit /b 1
