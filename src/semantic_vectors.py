# ==============================================================================
# ФАЙЛ: semantic_vectors.py
# НАЗНАЧЕНИЕ: Дистрибутивные векторы слов из глосс онтологии (TF-IDF + SVD, офлайн).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Семантические векторы слов из **глосс** онтологии — без внешних данных и сети.

Идея. Корпус = определения (глоссы) **обучающих** узлов. TF-IDF по документам-глоссам + SVD дают
вектор документа; вектор **слова** = взвешенное (по tf-idf) среднее векторов документов, где это
слово встречается. Такой вектор есть и у слова, чьей собственной глоссы мы НЕ знаем (cold-start),
если слово встречается в определениях других понятий.

Почему не «глосса самого слова»: глосса — атрибут **узла**, поэтому в честном протоколе (сплит по
узлам) она недоступна, а при сплите по леммам даёт утечку (измерено: «+0.135» был именно утечкой).
Здесь же используется только текст *других* определений ⇒ утечки по узлу нет.

Ограничение: покрытие. Редкие слова в глоссах не встречаются — для них вектора нет, и модель
опирается на символьные n-граммы (fallback).
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

import numpy as np

__all__ = ["GlossVectors", "tokens"]

_TOKEN = re.compile(r"[0-9a-zA-Zа-яА-ЯёЁ]{2,}")


def tokens(text) -> List[str]:
    """Токены текста: слова длиной ≥ 2 (латиница/кириллица/цифры), нижний регистр."""
    return _TOKEN.findall(str(text).lower())


class GlossVectors:
    """Дистрибутивные векторы слов, обученные на корпусе глосс (offline).

    ``fit(glosses)`` → ``vector(word)`` (единичный L2 или ``None``, если слова нет в корпусе).
    """

    def __init__(self, n_components: int = 48, min_df: int = 1, seed: int = 0):
        if n_components < 1:
            raise ValueError("n_components должен быть >= 1")
        self.n_components = int(n_components)
        self.min_df = int(min_df)
        self.seed = int(seed)
        self.words: List[str] = []
        self.index: Dict[str, int] = {}
        self.vec: Optional[np.ndarray] = None      # (V, k), строки — единичной нормы
        self.dim = 0                               # фактическая размерность (после SVD)

    def fit(self, glosses: Sequence[str]) -> "GlossVectors":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        docs = [d for d in (" ".join(tokens(g)) for g in glosses) if d.strip()]
        if len(docs) < 2:
            self.words, self.index, self.vec, self.dim = [], {}, None, 0
            return self
        tf = TfidfVectorizer(token_pattern=r"(?u)\b\w\w+\b", min_df=self.min_df)
        M = tf.fit_transform(docs)                                  # (D, V) sparse
        if M.shape[1] < 2:
            self.words, self.index, self.vec, self.dim = [], {}, None, 0
            return self
        k = max(1, min(self.n_components, M.shape[0] - 1, M.shape[1] - 1))
        U = TruncatedSVD(n_components=k, random_state=self.seed).fit_transform(M)   # (D, k)
        num = np.asarray(M.T @ U, dtype=float)                      # (V, k)
        den = np.asarray(M.sum(axis=0), dtype=float).ravel()        # (V,)
        den[den == 0.0] = 1.0
        V = num / den[:, None]
        nrm = np.linalg.norm(V, axis=1)
        nrm[nrm == 0.0] = 1.0
        self.vec = V / nrm[:, None]
        self.words = list(tf.get_feature_names_out())
        self.index = {w: i for i, w in enumerate(self.words)}
        self.dim = int(k)
        return self

    def vector(self, word: str) -> Optional[np.ndarray]:
        """Единичный вектор слова или ``None`` (нет слова в корпусе / нулевой вектор)."""
        if self.vec is None:
            return None
        i = self.index.get(str(word).strip().lower())
        if i is None:
            return None
        v = self.vec[i]
        return v.astype(float) if np.any(v) else None

    def has(self, word: str) -> bool:
        """Есть ли у слова дистрибутивный вектор (для отчёта покрытия)."""
        return self.vector(word) is not None

    def coverage(self, words: Sequence[str]) -> float:
        """Доля слов с вектором (0..1)."""
        if not len(words):
            return 0.0
        return sum(1 for w in words if self.has(w)) / float(len(words))
