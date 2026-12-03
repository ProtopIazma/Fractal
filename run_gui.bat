@echo off
rem ============================================================================
rem  Графический интерфейс: обе роли (МАСТЕР + ВОРКЕР) во вкладках.
rem  Двойной клик из Проводника; рабочий каталог = папка этого файла.
rem ============================================================================
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m src.gui --role both
    exit /b 0
)
if exist ".venv\Scripts\python.exe" (
    start "" ".venv\Scripts\python.exe" -m src.gui --role both
    exit /b 0
)
echo [error] Не найдено окружение .venv. Установите зависимости:  pip install -e ".[full]"
pause
