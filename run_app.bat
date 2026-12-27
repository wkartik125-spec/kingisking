@echo off
REM Windows launcher. Activate your virtual environment first (.venv\Scripts\activate).
cd /d "%~dp0"
streamlit run app.py --server.address 127.0.0.1
