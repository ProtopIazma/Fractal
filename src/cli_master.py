# ==============================================================================
# ФАЙЛ: cli_master.py
# НАЗНАЧЕНИЕ: Запуск мастер-роли: ``python -m src.cli_master split|merge|classify|place``.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Модульный запуск МАСТЕР-роли (эквивалент консольной ``fractal-master``).

Мастеру нужен полный стек (онтология, ``data/``) — см. ``pyproject.toml`` (``.[full]``).

    python -m src.cli_master split  --source models/model_en --k 3 --out work
    python -m src.cli_master merge  --parts-dir work --out work/merged
    python -m src.cli_master classify --model work/merged --word cat --level 2
"""
from __future__ import annotations

from src.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
