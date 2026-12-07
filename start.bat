@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title SentimentLab Launcher
set "LOG=%CD%\sentimentlab-startup.log"
echo START %DATE% %TIME% > "%LOG%"
echo Working directory: %CD% >> "%LOG%"
echo =============================================
echo SentimentLab - Windows launcher
echo =============================================
if not exist "app.py" goto NO_PROJECT
if not exist ".venv\Scripts\python.exe" goto CREATE_VENV
goto INSTALL
:CREATE_VENV
echo [1/4] Checking Python 3.11...
py -3.11 --version >> "%LOG%" 2>&1
if not errorlevel 1 goto USE_PY
python --version >> "%LOG%" 2>&1
if errorlevel 1 goto NO_PYTHON
python -c "import sys; sys.exit(0 if sys.version_info[:2] == (3,11) else 1)" >> "%LOG%" 2>&1
if errorlevel 1 goto NO_PYTHON
python -m venv .venv >> "%LOG%" 2>&1
if errorlevel 1 goto FAILURE
goto INSTALL
:USE_PY
py -3.11 -m venv .venv >> "%LOG%" 2>&1
if errorlevel 1 goto FAILURE
:INSTALL
echo [2/4] Installing requirements (see log)...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements-bert.txt >> "%LOG%" 2>&1
if errorlevel 1 goto FAILURE
echo [3/4] Checking trained models...
if exist "models\bert_v2\model.safetensors" goto RUN_APP
if not exist "sentimentlab-v2-inference.zip" goto NO_MODELS
".venv\Scripts\python.exe" install_models.py sentimentlab-v2-inference.zip >> "%LOG%" 2>&1
if errorlevel 1 goto FAILURE
:RUN_APP
echo [4/4] Starting app...
echo Open http://localhost:8501 in your browser.
echo Press Ctrl+C here to stop the server.
start "" "http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --server.port 8501
if errorlevel 1 goto FAILURE
goto END
:NO_PROJECT
echo ERROR: app.py is missing. Unzip the entire repository.
echo ERROR: app.py missing >> "%LOG%"
goto FAILURE
:NO_PYTHON
echo ERROR: Python 3.11 not found. Please install Python 3.11.
echo ERROR: Python 3.11 not found >> "%LOG%"
goto FAILURE
:NO_MODELS
echo ERROR: sentimentlab-v2-inference.zip is missing.
echo Put the ZIP file next to start.bat without extracting it.
echo ERROR: model archive missing >> "%LOG%"
goto FAILURE
:FAILURE
echo.
echo Launch failed. Please send sentimentlab-startup.log.
echo The log is located in: %CD%
pause
exit /b 1
:END
echo Application stopped.
pause
exit /b 0
