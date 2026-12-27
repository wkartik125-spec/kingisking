@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat goto nosetup
call .venv\Scripts\activate.bat
if not exist models\best.pt echo WARNING: models\best.pt is missing. Put best.pt in the models folder.
echo Starting EYES OF THE DEVIL... keep this window open. Browser: http://localhost:8501
streamlit run app.py --server.address 127.0.0.1
pause
exit /b 0
:nosetup
echo Please run SETUP_FIRST_TIME.bat first (only once).
pause
exit /b 1
