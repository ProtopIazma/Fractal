@echo off
rem ============================================================================
rem  Графический интерфейс: обе роли (МАСТЕР + ВОРКЕР) во вкладках.
rem  Двойной клик из Проводника; рабочий каталог = папка этого файла.
rem ============================================================================
cd /d "%~dp0"
chcp 65001 >nul
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m src.gui --role both
    exit /b 0
)
if exist ".venv\Scripts\python.exe" (
    start "" ".venv\Scripts\python.exe" -m src.gui --role both
    exit /b 0
)
echo [error] Не найдено окружение .venv. Установите зависимости (из корня проекта):
echo     uv venv .venv --python 3.12
echo     uv pip install -e ".[full]"
pause
