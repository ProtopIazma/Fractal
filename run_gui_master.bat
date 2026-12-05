@echo off
rem ============================================================================
rem  Запуск графического интерфейса МАСТЕРА (двойной клик из Проводника).
rem  Рабочий каталог = папка этого файла (корень проекта), чтобы работали
rem  относительные пути models\ , data\ , work\ .
rem ============================================================================
cd /d "%~dp0"
chcp 65001 >nul
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m src.gui --role master
    exit /b 0
)
if exist ".venv\Scripts\python.exe" (
    start "" ".venv\Scripts\python.exe" -m src.gui --role master
    exit /b 0
)
echo [error] Не найдено окружение .venv.
echo Создайте его и установите зависимости (из корня проекта):
echo     uv venv .venv --python 3.12
echo     uv pip install -e ".[full]"
pause
