# ==============================================================================
# ФАЙЛ: fractal_memory.py
# НАЗНАЧЕНИЕ: Ассоциативная память фраз: запись форм в G + чтение (поиск) по d_p.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — docs/SPEC_VECTORS.md.
# ==============================================================================
"""Ассоциативная память фраз: **запись** (в ``G``) + **чтение** (поиск) на векторном слое.

Запись безпотерянная: каждая фраза кладётся в ``GlobalVector`` (словарь форм + указатели).
Чтение — два режима (как в ``docs/SPEC_VECTORS.md`` §5):

  * **по ролям** (``recall``) — ближайшая сохранённая фраза по ``PhraseLayout.distance``
    (``max`` по блокам ``d_p``): различает роли (агент↔пациент), выдаёт нужную фразу;
  * **суперпозиция** (``recall_superposition``) — числовая сумма филлеров (мешок слов):
    роли теряются ⇒ «кошка видит собаку» и «собака видит кошку» **коллизируют**.

Первый режим — «точечное чтение» структуры, второй — «нечёткий поиск» (что и заявлено:
суперпозиция — только режим поиска, не хранилище).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.global_vector import GlobalVector
from src.fractal_vector import FractalVector

__all__ = ["FractalMemory"]


class FractalMemory:
    """Память фраз: ``remember`` (запись в ``G``) + ``recall``/``recall_superposition`` (чтение)."""

    def __init__(self, layout, gv: GlobalVector = None):
        self.layout = layout
        self.gv = gv if gv is not None else GlobalVector(layout.q)
        self._slots: List[Dict[str, str]] = []
        self._vecs: List[FractalVector] = []
        self._labels: List[Optional[str]] = []
        self._forms: List[tuple] = []

    def __len__(self) -> int:
        return len(self._vecs)

    def _bag(self, slots: Dict[str, str]):
        """Мешок слов: сумма векторов филлеров (в пространстве понятий, без ролей)."""
        total = None
        for role in ("pred", "agent", "patient"):
            val = slots.get(role)
            if val is None:
                continue
            for w in ([val] if isinstance(val, str) else val):
                v = self.layout.concepts.vector(w)
                total = v if total is None else total + v
        return total

    def remember(self, slots: Dict[str, str], label: Optional[str] = None) -> int:
        """Записать фразу в ``G`` и в индекс; вернуть её позицию (id)."""
        form = self.gv.form_of(self.layout, slots)
        self.gv.record(form)
        self._forms.append(form)
        self._vecs.append(self.layout.encode(slots))
        self._slots.append(dict(slots))
        self._labels.append(label)
        return len(self._vecs) - 1

    def _matrix(self) -> np.ndarray:
        """Матрица сохранённых векторов ``(n, dim)`` (кэш; перестраивается при росте)."""
        n = len(self._vecs)
        M = getattr(self, "_Mcache", None)
        if M is None or M.shape[0] != n:
            M = (np.vstack([v.coords for v in self._vecs]) if n
                 else np.zeros((0, int(self.layout.dim)), dtype=int))
            self._Mcache = M
        return M

    def _cols(self, roles) -> np.ndarray:
        cols: List[int] = []
        for r in roles:
            a, b = self.layout._role_slice(r)
            cols.extend(range(a, b))
        return np.asarray(cols, dtype=int)

    def recall(self, slots: Dict[str, str], k: int = 1,
               partial: bool = True) -> List[Tuple[Optional[str], float]]:
        """Ближайшие ``k`` фраз по РОЛЯМ запроса (векторизовано; ранжирование по ``v_q``).

        ``partial=True`` — сравниваются только роли, присутствующие в ``slots`` (пропущенные —
        «джокер»); ``partial=False`` — все разряды вектора. Ранжируем по индексу первого различия
        ``v_q`` (``-1`` = совпадение), а НЕ по float ``q**(-v_q)``: при глубоком различии float
        **уходит в 0** (underflow), и точное совпадение могло бы проиграть по порядку.
        """
        n = len(self._vecs)
        if n == 0:
            return []
        q = self.layout.encode(slots).coords
        if partial:
            cols = self._cols(tuple(slots))
            qsub = q[cols]
            M = self._matrix()[:, cols]
        else:
            qsub = q
            M = self._matrix()
        diff = (M != qsub[None, :])
        anyd = diff.any(axis=1)
        vq = np.where(anyd, np.argmax(diff, axis=1), -1)
        order = np.argsort(vq, kind="stable")[:max(1, int(k))]
        dists = np.where(vq >= 0, np.float_power(self.layout.q, -np.maximum(vq, 0)), 0.0)
        return [(self._labels[int(i)], float(dists[int(i)])) for i in order]

    def recall_superposition(self, slots: Dict[str, str], k: int = 1) -> List[Tuple[Optional[str], float]]:
        """Ближайшие ``k`` фраз по суперпозиции (мешок слов) — роли теряются."""
        q = self._bag(slots)
        ds = [q.distance(self._bag(s)) for s in self._slots]
        order = sorted(range(len(ds)), key=lambda i: (ds[i], i))
        return [(self._labels[i], ds[i]) for i in order[:max(1, int(k))]]

    def stats(self) -> dict:
        return {"n_phrases": len(self), "n_forms": len(self.gv.defs), "q": self.layout.q}

    def vectors(self) -> List[FractalVector]:
        """Копия списка векторов сохранённых фраз (для агрегатов/оценки)."""
        return list(self._vecs)

    def slots_list(self) -> List[Dict[str, str]]:
        """Копия списка слотов сохранённых фраз."""
        return list(self._slots)
