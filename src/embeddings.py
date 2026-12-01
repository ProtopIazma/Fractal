# ==============================================================================
# ФАЙЛ: embeddings.py
# НАЗНАЧЕНИЕ: Плагин внешних векторов слов (GloVe/word2vec .txt) — семантика вне ядра.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Плагин внешних векторов слов (текстовый формат ``word v1 … vd``) — ОПЦИЯ вне ядра.

Формат: строки ``word v1 v2 … vd`` (GloVe ``glove.6B.100d.txt`` и аналоги). Файл лежит **вне
репозитория** (и вне Dropbox), путь передаётся аргументом; векторы L2-нормируются.

Интерфейс совпадает с ``GlossVectors`` (``dim``, ``vector``, ``has``, ``coverage``), поэтому
подключается в ``InductiveEncoder(semantic="glossvec", vectors=...)`` без изменений энкодера.

Контракт проекта «офлайн и без внешних данных» не нарушается: ядро и тесты работают без этих
векторов; вызывающий код (``scripts/run_inductive.py --semantic glove``) обязан корректно
откатиться на символьные признаки, если файла нет.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import numpy as np

__all__ = ["WordVectors", "DEFAULT_GLOVE_PATH"]

DEFAULT_GLOVE_PATH = os.path.join(os.path.expanduser("~"), ".cache", "embeddings",
                                  "glove.6B.100d.txt")


class WordVectors:
    """Векторы слов из текстового файла: ``{word: единичный вектор}`` (dim — размерность)."""

    def __init__(self, path: str = None, dim: int = 0):
        self.path = str(path) if path else None
        self.dim = int(dim)
        self.index: Dict[str, int] = {}
        self.vec: Optional[np.ndarray] = None

    def load(self, path: str = None) -> "WordVectors":
        """Прочитать файл (по умолчанию — ``DEFAULT_GLOVE_PATH``).

        При отсутствии/битом файле — остаться пустым (``dim == 0``), чтобы вызывающий код мог
        корректно откатиться на символьные признаки.
        """
        p = str(path or self.path or DEFAULT_GLOVE_PATH)
        if not p or not os.path.isfile(p):
            return self
        words: List[str] = []
        rows: List[np.ndarray] = []
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.rstrip().split(" ")
                if len(parts) < 3:
                    continue
                try:
                    v = np.asarray(parts[1:], dtype=np.float32)
                except ValueError:
                    continue
                if self.dim and v.size != self.dim:
                    continue
                if not self.dim:
                    self.dim = int(v.size)
                words.append(parts[0].lower())
                rows.append(v)
        if not rows or not self.dim:
            return self
        M = np.vstack(rows)
        nrm = np.linalg.norm(M, axis=1)
        nrm[nrm == 0.0] = 1.0
        self.vec = M / nrm[:, None]
        self.index = {w: i for i, w in enumerate(words)}
        self.path = p
        return self

    def vector(self, word: str) -> Optional[np.ndarray]:
        """Единичный вектор слова или ``None`` (OOV/нет файла)."""
        if self.vec is None:
            return None
        i = self.index.get(str(word).strip().lower())
        return None if i is None else self.vec[i].astype(float)

    def has(self, word: str) -> bool:
        return self.vector(word) is not None

    def coverage(self, words: Sequence[str]) -> float:
        """Доля слов с вектором (0..1)."""
        if not len(words):
            return 0.0
        return sum(1 for w in words if self.has(w)) / float(len(words))
