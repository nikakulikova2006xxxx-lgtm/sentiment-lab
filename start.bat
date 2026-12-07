@echo off
chcp 65001 >nul
title SentimentLab - запуск приложения
cd /d "%~dp0"
echo === SentimentLab: первый запуск ===
where py >nul 2>nul
if errorlevel 1 (
  echo Не найден Python Launcher. Установите Python 3.11 с python.org
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv
  if errorlevel 1 (
    echo Не удалось создать окружение Python 3.11.
    pause
    exit /b 1
  )
)
call ".venv\Scripts\activate.bat"
python -m pip install --disable-pip-version-check -r requirements-bert.txt
if errorlevel 1 (
  echo Ошибка установки зависимостей.
  pause
  exit /b 1
)
if not exist "models\bert_v2\config.json" (
  if exist "sentimentlab-v2-inference.zip" (
    python install_models.py sentimentlab-v2-inference.zip
    if errorlevel 1 (
      echo Ошибка установки моделей.
      pause
      exit /b 1
    )
  ) else (
    echo Архив sentimentlab-v2-inference.zip не найден рядом с start.bat.
    echo Поместите полученный из Colab ZIP в папку проекта.
    pause
    exit /b 1
  )
)
echo Открываем SentimentLab в браузере...
python -m streamlit run app.py
pause
