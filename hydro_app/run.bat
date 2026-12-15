@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "ENV_PY=.venv\Scripts\python.exe"
if exist "%ENV_PY%" goto deps
set "PY=python"
where py >nul 2>&1 && set "PY=py -3"
%PY% -c "import sys; assert sys.version_info >= (3,10)" >nul 2>&1
if errorlevel 1 goto no_python
echo Создаю локальное окружение Python...
%PY% -m venv .venv
if errorlevel 1 goto fail
:deps
"%ENV_PY%" -c "import numpy, streamlit, matplotlib, PIL; assert int(numpy.__version__.split(chr(46))[0]) >= 2" >nul 2>&1
if not errorlevel 1 goto start
echo Устанавливаю зависимости для первого запуска. Нужен интернет.
"%ENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto fail
:start
"%ENV_PY%" -m streamlit run app.py --server.address 127.0.0.1 --server.headless false --browser.gatherUsageStats false
if errorlevel 1 goto fail
exit /b 0
:no_python
echo Установите Python 3.12 или 3.13 с параметром Add Python to PATH.
pause
exit /b 1
:fail
echo Не удалось запустить приложение. Подробности выше и в README.md.
pause
exit /b 1

