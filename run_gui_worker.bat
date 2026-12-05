@echo off
rem ============================================================================
rem  Запуск графического интерфейса ВОРКЕРА (двойной клик из Проводника).
rem  Рабочий каталог = папка этого файла; воркеру нужен только numpy.
rem ============================================================================
cd /d "%~dp0"
chcp 65001 >nul
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m src.gui --role worker
    exit /b 0
)
if exist ".venv\Scripts\python.exe" (
    start "" ".venv\Scripts\python.exe" -m src.gui --role worker
    exit /b 0
)
echo [error] Не найдено окружение .venv.
echo Создайте его и установите зависимости (воркеру нужен только numpy):
echo     uv venv .venv --python 3.12
echo     uv pip install .
pause
