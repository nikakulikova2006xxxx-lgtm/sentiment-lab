@echo off
setlocal
chcp 65001 >nul
title SentimentLab - запуск и диагностика
cd /d "%~dp0"
set "LOG=%~dp0sentimentlab-startup.log"
echo ======================================================
echo SentimentLab - запуск
echo Папка: %CD%
echo Журнал: %LOG%
echo ======================================================
echo [START] %date% %time% > "%LOG%"
echo Directory: %CD% >> "%LOG%"
if not exist "app.py" goto missing_project

set "PYTHON_CMD="
where py >nul 2>nul
if not errorlevel 1 (
  py -3.11 -c "import sys; assert sys.version_info[:2] == (3,11)" >nul 2>nul
  if not errorlevel 1 set "PYTHON_CMD=py -3.11"
)
if not defined PYTHON_CMD (
  where python >nul 2>nul
  if not errorlevel 1 (
    python -c "import sys; assert sys.version_info[:2] == (3,11)" >nul 2>nul
    if not errorlevel 1 set "PYTHON_CMD=python"
  )
)
if not defined PYTHON_CMD goto python_missing
echo [1/4] Python 3.11: %PYTHON_CMD%
echo Python: %PYTHON_CMD% >> "%LOG%"
if not exist ".venv\Scripts\python.exe" (
  echo [2/4] Создаём виртуальное окружение...
  %PYTHON_CMD% -m venv ".venv" >> "%LOG%" 2>&1
  if errorlevel 1 goto failed
) else (
  echo [2/4] Окружение существует
)
set "VENV_PY=%CD%\.venv\Scripts\python.exe"
echo [3/4] Проверяем и устанавливаем зависимости...
"%VENV_PY%" -m pip install --disable-pip-version-check -r requirements-bert.txt >> "%LOG%" 2>&1
if errorlevel 1 goto failed
if not exist "models\bert_v2\model.safetensors" (
  if not exist "sentimentlab-v2-inference.zip" goto missing_archive
  echo [4/4] Распаковываем обученные модели...
  "%VENV_PY%" install_models.py sentimentlab-v2-inference.zip >> "%LOG%" 2>&1
  if errorlevel 1 goto failed
) else (
  echo [4/4] Модель обнаружена
)
echo Открываем http://localhost:8501
start "" "http://localhost:8501"
echo Для остановки приложения нажмите Ctrl+C в этом окне.
"%VENV_PY%" -m streamlit run app.py --server.headless true --server.port 8501 >> "%LOG%" 2>&1
if errorlevel 1 goto failed
goto finished

:missing_project
echo ОШИБКА: рядом со start.bat нет app.py. Распакуйте весь репозиторий.
echo ERROR: app.py not found >> "%LOG%"
goto failed

:python_missing
echo ОШИБКА: не найден Python 3.11.
echo Установите Python 3.11 (python.org), затем запустите start.bat ещё раз.
echo ERROR: Python 3.11 not available >> "%LOG%"
goto failed

:missing_archive
echo ОШИБКА: не найден sentimentlab-v2-inference.zip.
echo Скопируйте ваш ZIP с моделями сюда: %CD%
echo ERROR: weights archive missing >> "%LOG%"
goto failed

:failed
echo.
echo ================== ОШИБКА ==================
echo Запуск не завершился. Откройте sentimentlab-startup.log
echo и отправьте последние строки из файла.
echo Журнал: %LOG%
pause
exit /b 1

:finished
echo Приложение остановлено.
pause
exit /b 0
