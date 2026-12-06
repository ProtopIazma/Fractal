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

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.global_vector import GlobalVector
from src.fractal_vector import FractalVector
from src.fsutil import sha256_file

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
        self._groups: List[Optional[int]] = []           # группа записи (для split/merge)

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

    def remember(self, slots: Dict[str, str], label: Optional[str] = None,
                 group: Optional[int] = None) -> int:
        """Записать фразу в ``G`` и в индекс; вернуть её позицию (id)."""
        form = self.gv.form_of(self.layout, slots)
        self.gv.record(form)
        self._forms.append(form)
        self._vecs.append(self.layout.encode(slots))
        self._slots.append(dict(slots))
        self._labels.append(label)
        self._groups.append(group)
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
               partial: bool = True, group: Optional[int] = None) -> List[Tuple[Optional[str], float]]:
        """Ближайшие ``k`` фраз по РОЛЯМ запроса (векторизовано; ранжирование по ``v_q``).

        ``partial=True`` — сравниваются только роли, присутствующие в ``slots`` (пропущенные —
        «джокер»); ``partial=False`` — все разряды вектора. ``group`` — ограничить одной группой
        (для точной декомпозиции: ``recall(..., group=g)`` == поиск в ``split``-части ``g``).
        Ранжируем по индексу первого различия ``v_q`` (``-1`` = совпадение), а НЕ по float
        ``q**(-v_q)`` (при глубоком различии float уходит в 0 — underflow).
        """
        n = len(self._vecs)
        if n == 0:
            return []
        rows = None
        if group is not None:
            rows = np.array([i for i, g in enumerate(self._groups) if g == group], dtype=int)
            if rows.size == 0:
                return []
        q = self.layout.encode(slots).coords
        if partial:
            cols = self._cols(tuple(slots))
            qsub = q[cols]
            M = self._matrix()[:, cols]
        else:
            qsub = q
            M = self._matrix()
        if rows is not None:
            M = M[rows]
        diff = (M != qsub[None, :])
        anyd = diff.any(axis=1)
        vq = np.where(anyd, np.argmax(diff, axis=1), -1)
        order = np.argsort(vq, kind="stable")[:max(1, int(k))]
        dists = np.where(vq >= 0, np.float_power(self.layout.q, -np.maximum(vq, 0)), 0.0)
        dv = dists[order]
        idx = rows[order] if rows is not None else order
        return [(self._labels[int(i)], float(d)) for i, d in zip(idx, dv)]

    def recall_superposition(self, slots: Dict[str, str], k: int = 1) -> List[Tuple[Optional[str], float]]:
        """Ближайшие ``k`` фраз по суперпозиции (мешок слов) — роли теряются."""
        q = self._bag(slots)
        ds = [q.distance(self._bag(s)) for s in self._slots]
        order = sorted(range(len(ds)), key=lambda i: (ds[i], i))
        return [(self._labels[i], ds[i]) for i in order[:max(1, int(k))]]

    def stats(self) -> dict:
        return {"n_phrases": len(self), "n_forms": len(self.gv.defs), "q": self.layout.q}

    # ---- параллелизм: разбиение/слияние (точная декомпозиция I12/I13) ----

    def _rebuild_gv(self) -> None:
        self.gv = GlobalVector(self.layout.q)
        for f in self._forms:
            self.gv.record(f)

    def split(self, k: int, seed: int = 0) -> List["FractalMemory"]:
        """Разбить память на ``k`` независимых частей (дизъюнктные подмножества; у каждой свой ``G``)."""
        n = len(self._vecs)
        k = max(1, min(int(k), n)) if n else 1
        rng = np.random.default_rng(seed)
        order = rng.permutation(n)
        parts = [FractalMemory(self.layout) for _ in range(k)]
        for pos, i in enumerate(order):
            g = pos % k
            p = parts[g]
            i = int(i)
            p._vecs.append(self._vecs[i]); p._labels.append(self._labels[i])
            p._slots.append(self._slots[i]); p._forms.append(self._forms[i])
            p._groups.append(g)
        for p in parts:
            p._Mcache = None
            p._rebuild_gv()
        return parts

    @staticmethod
    def merge(memories) -> "FractalMemory":
        """Слить части: все записи сохранены, у каждой — её ``group``.

        Точная декомпозиция: ``merged.recall(..., group=g)`` == ``parts[g].recall(...)``.
        """
        memories = list(memories)
        if not memories:
            raise ValueError("нет частей для слияния")
        out = FractalMemory(memories[0].layout)
        for m in memories:
            out._vecs.extend(m._vecs); out._labels.extend(m._labels)
            out._slots.extend(m._slots); out._forms.extend(m._forms)
            out._groups.extend(m._groups)
        out._Mcache = None
        out._rebuild_gv()
        return out

    # ---- сохранение / загрузка (переносимость) ----

    def save(self, path: str) -> str:
        """Сохранить память (слова + записи) в JSON; вернуть sha256 файла.

        Сохраняется САМОДОСТАТОЧНО: признаки слов (для восстановления раскладки/`G`) + записи.
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        cs = self.layout.concepts
        data = {"schema": 1, "q": self.layout.q, "mode": cs.basis.mode,
                "roles": list(self.layout.roles), "flags": list(self.layout.flags),
                "feature_sets": {w: list(fs) for w, fs in cs.feature_sets.items()},
                "slots": self._slots, "labels": self._labels, "groups": self._groups}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
        return sha256_file(path)

    @classmethod
    def load(cls, path: str) -> "FractalMemory":
        """Загрузить память (обратная к ``save``): пересобирает раскладку и записи."""
        from src.fractal_features import ConceptFeatures
        from src.phrase_vector import PhraseLayout
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        concepts = ConceptFeatures(d["feature_sets"], mode=d["mode"])
        layout = PhraseLayout(concepts, roles=tuple(d["roles"]), flags=tuple(d["flags"]))
        m = cls(layout)
        for slots, label, group in zip(d["slots"], d["labels"], d["groups"]):
            m.remember(slots, label, group)
        return m

    def vectors(self) -> List[FractalVector]:
        """Копия списка векторов сохранённых фраз (для агрегатов/оценки)."""
        return list(self._vecs)

    def slots_list(self) -> List[Dict[str, str]]:
        """Копия списка слотов сохранённых фраз."""
        return list(self._slots)

    def forms(self) -> List[tuple]:
        """Копия списка форм сохранённых фраз (для оценки сжатия)."""
        return list(self._forms)
