# ==============================================================================
# ФАЙЛ: fsutil.py
# НАЗНАЧЕНИЕ: Мелкие файловые утилиты без тяжёлых зависимостей (sha256).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Файловые утилиты (только stdlib). Вынесено из ``ontology_io``, чтобы воркеру-профилю
не требовалась онтология (см. ``src/runner.py``, ``docs/PARALLEL.md``).
"""
from __future__ import annotations

import hashlib

__all__ = ["sha256_file"]


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    """sha256 файла потоково (для больших ``model.npz``)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()
