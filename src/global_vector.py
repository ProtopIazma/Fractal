# ==============================================================================
# ФАЙЛ: global_vector.py
# НАЗНАЧЕНИЕ: Глобальный вектор G: безпотерянная фрактальная грамматика с указателями.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — docs/SPEC_VECTORS.md.
# ==============================================================================
"""Глобальный вектор ``G`` — безпотерянная фрактальная грамматика с **указателями**.

Слово/фраза — **форма** над алгеброй ``FractalVector`` (``Z_q^D``). Форма рекурсивна:

  * ``("s", role, coords)`` — атом-слот: вектор филлера, размещённый в блоке роли;
  * ``("p", *slots)``       — фраза: сумма слотов (прямая сумма блоков);
  * ``("R", id)``           — **указатель** (back-reference) на уже сохранённую форму ``G``.

``G`` — растущий словарь форм (``defs``). ``encode`` **сжимает** форму в программу
указателей (что уже в словаре — ссылка, что ново — инлайн); ``record`` добавляет форму
(и её подформы) в словарь; ``decode`` **разворачивает** программу обратно; ``value``
вычисляет вектор.

Инвариант (безпотерянность): ``value(decode(encode(f))) == value(f)`` **точно** (алгебра
точная). MDL: подформа становится указателем, только если она **уже в словаре** (порог
``min_ref_size``). Фрактальность/неограниченность: словарь растёт, повторы ссылаются
(как в архиваторе); указатель = адрес-индекс, разворот = инлайн.
Спецификация — ``docs/SPEC_VECTORS.md``.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np

from src.fractal_vector import FractalVector
from src.fsutil import sha256_file
from src.padic_base import require_prime

__all__ = ["GlobalVector"]

Form = tuple


class GlobalVector:
    """Растущий словарь форм ``G`` + сжатие/разворот указателей над ``FractalVector``."""

    def __init__(self, q: int, min_ref_size: int = 1):
        self.q = require_prime(q, name="q")
        self.min_ref_size = int(min_ref_size)
        self.defs: List[Form] = []                 # id -> форма
        self._index: Dict[Form, int] = {}          # форма -> id

    # ---- сборка форм ----

    def slot(self, role: str, vec: FractalVector) -> Form:
        """Атом-слот: вектор ``vec`` (уже размещён в блоке роли) как форма."""
        if int(vec.q) != self.q:
            raise ValueError("база q вектора не совпадает с G")
        return ("s", str(role), tuple(int(x) for x in vec.coords))

    def phrase(self, *slots: Form) -> Form:
        """Фраза из слотов (сумма; дети канонически упорядочены)."""
        if not slots:
            raise ValueError("пустая фраза")
        return self._norm(("p",) + tuple(slots))

    def form_of(self, layout, slots: Dict[str, str]) -> Form:
        """Собрать фразу из раскладки ``PhraseLayout`` и ``slots``.

        Слот компактен: хранит ТОЛЬКО блок роли (``dc`` разрядов), а не полный вектор раскладки
        (≈ в ``len(roles)`` раз меньше ⇒ быстрее хэши/память ``G``). ``value`` собирает вектор,
        размещая блоки по ролям (нужен ``layout``).
        """
        parts = []
        for r, w in sorted(slots.items()):
            parts.append(("s", r, tuple(int(x) for x in layout._slot_block(r, w))))
        return self.phrase(*parts)

    @staticmethod
    def _norm(form: Form) -> Form:
        if form and form[0] == "p":
            return ("p",) + tuple(sorted(form[1:], key=repr))
        return form

    # ---- размер / статистика ----

    def size(self, form: Form) -> int:
        """Число узлов формы (``p`` — 1 + дети; ``s``/``R`` — 1)."""
        if form[0] == "p":
            return 1 + sum(self.size(c) for c in form[1:])
        return 1

    def n_refs(self, prog: Form) -> int:
        """Число указателей ``R`` в программе."""
        if prog[0] == "R":
            return 1
        if prog[0] == "p":
            return sum(self.n_refs(c) for c in prog[1:])
        return 0

    def stats(self) -> dict:
        return {"n_forms": len(self.defs), "q": self.q, "min_ref_size": self.min_ref_size}

    # ---- словарь ----

    def record(self, form: Form) -> int:
        """Добавить форму (и её подформы) в словарь ``G``; вернуть id."""
        form = self._norm(form)
        if form in self._index:
            return self._index[form]
        if form[0] == "p":
            for c in form[1:]:
                self.record(c)
        self._index[form] = len(self.defs)
        self.defs.append(form)
        return self._index[form]

    def has(self, form: Form) -> bool:
        return self._norm(form) in self._index

    # ---- сжатие / разворот ----

    def encode(self, form: Form) -> Form:
        """Сжать форму в программу указателей по текущему словарю ``G``."""
        return self._compress(self._norm(form))

    def _compress(self, form: Form) -> Form:
        form = self._norm(form)
        if form in self._index and self.size(form) >= self.min_ref_size:
            return ("R", self._index[form])
        if form[0] == "p":
            return ("p",) + tuple(self._compress(c) for c in form[1:])
        return form

    def decode(self, prog: Form) -> Form:
        """Развернуть программу указателей обратно в полную форму."""
        tag = prog[0]
        if tag == "R":
            return self.decode(self.defs[prog[1]])
        if tag == "p":
            return ("p",) + tuple(self.decode(c) for c in prog[1:])
        return prog

    def value(self, prog: Form, layout=None) -> FractalVector:
        """Вычислить вектор формы/программы.

        ``layout`` нужен для компактных слотов (блоков): блок размещается в своей роли. Без
        ``layout`` слот трактуется как готовый вектор (legacy).
        """
        tag = prog[0]
        if tag == "R":
            return self.value(self.defs[prog[1]], layout)
        if tag == "s":
            role, coords = prog[1], prog[2]
            if layout is None:
                return FractalVector(coords, self.q)
            a, b = layout._role_slice(role)
            full = np.zeros(int(layout.dim), dtype=np.int64)
            full[a:b] = np.asarray(coords, dtype=np.int64)
            return FractalVector(full, self.q)
        vals = [self.value(c, layout) for c in prog[1:]]
        total = vals[0]
        for v in vals[1:]:
            total = total + v
        return total

    # ---- сохранение / загрузка (переносимость) ----

    @staticmethod
    def _to_lists(x):
        return [GlobalVector._to_lists(y) for y in x] if isinstance(x, tuple) else x

    @staticmethod
    def _to_tuples(x):
        return tuple(GlobalVector._to_tuples(y) for y in x) if isinstance(x, list) else x

    def save(self, path: str) -> str:
        """Сохранить словарь форм ``G`` (JSON); вернуть sha256 файла."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        data = {"schema": 1, "q": self.q, "min_ref_size": self.min_ref_size,
                "defs": [self._to_lists(f) for f in self.defs]}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
        return sha256_file(path)

    @classmethod
    def load(cls, path: str) -> "GlobalVector":
        """Загрузить ``G`` из JSON (обратная к ``save``)."""
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        gv = cls(int(d["q"]), min_ref_size=int(d.get("min_ref_size", 1)))
        gv.defs = [cls._to_tuples(x) for x in d["defs"]]
        gv._index = {f: i for i, f in enumerate(gv.defs)}
        return gv
