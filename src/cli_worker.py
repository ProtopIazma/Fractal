# ==============================================================================
# ФАЙЛ: cli_worker.py
# НАЗНАЧЕНИЕ: Запуск воркер-роли: ``python -m src.cli_worker train-part ...``.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Модульный запуск ВОРКЕР-роли.

Эквивалент консольной команды ``fractal-worker``. Удобно, когда пакет установлен, но
консольный скрипт не в PATH::

    python -m src.cli_worker train-part --part work/part_0 --epochs 20
    python -m src.cli_worker info --model work/part_0

Никакой онтологии и ``data/`` не требуется (см. ``src/runner.py``, ``docs/PARALLEL.md``).
"""
from __future__ import annotations

from src.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
