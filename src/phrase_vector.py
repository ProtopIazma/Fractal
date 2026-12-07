# ==============================================================================
# ФАЙЛ: phrase_vector.py
# НАЗНАЧЕНИЕ: Фразовый вектор: |объект|+|действие|+|субъект| = |результат|, роли = блоки.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — docs/SPEC_VECTORS.md.
# ==============================================================================
"""Фразовый (составной) вектор: роли — блоки прямой суммы в ``Z_q^D``.

Из ``docs/SPEC_VECTORS.md`` (§4): предложение — вектор ``|объект| + |действие| + |субъект|``.
Чтобы это НЕ было мешком слов, каждая роль занимает **свой блок** (прямая сумма):

    V(фраза) = ⊕_{роль} ( вектор филлера в блоке роли )  ⊕  ( флаги: да/нет )

Следствия:

  * **порядок слов не важен** — раскладка по РОЛЯМ (канонизация): актив/пассив дают один вектор;
  * **перестановка ролей различима** — «кошка видит собаку» и «собака видит кошку» различаются,
    тогда как их **мешок слов совпадает** (аддитивная сумма коммутативна ⇒ коллизия);
  * **точность/обратимость** — блоки можно вычесть/заменить (``role_vector`` ↔ ``slot_vector``);
  * **метрика** — ``max`` по блокам ``d_p`` («роль важнее слова», ультраметрика сохраняется).

Слова-филлеры берутся из признакового слоя (``fractal_features.ConceptFeatures``).
"""
from __future__ import annotations

from typing import Dict, Iterable, Iterator, Tuple

import numpy as np

from src.fractal_features import ConceptFeatures
from src.fractal_vector import FractalSpace, FractalVector

__all__ = ["PhraseLayout"]

_DEFAULT_ROLES = ("pred", "agent", "patient", "recipient", "instrument", "location")
_DEFAULT_FLAGS = ("question",)


class PhraseLayout:
    """Раскладка фразы по ролям: кодирование/декодирование и ролевая метрика."""

    def __init__(self, concepts: ConceptFeatures, roles: Iterable[str] = _DEFAULT_ROLES,
                 flags: Iterable[str] = _DEFAULT_FLAGS):
        if not isinstance(concepts, ConceptFeatures):
            raise TypeError("concepts должен быть ConceptFeatures")
        self.concepts = concepts
        self.roles = tuple(roles)
        self.flags = tuple(flags)
        if not self.roles:
            raise ValueError("нужна хотя бы одна роль")
        self.dc = int(concepts.basis.space.dim)          # ширина блока = размерность понятий
        self.q = int(concepts.basis.q)
        self.dim = len(self.roles) * self.dc + len(self.flags)
        self.space = FractalSpace(self.dim, self.q)
        self._ridx = {r: i for i, r in enumerate(self.roles)}

    # ---- блоки ----

    def _role_slice(self, role: str) -> Tuple[int, int]:
        if role not in self._ridx:
            raise KeyError(f"неизвестная роль: {role} (есть: {self.roles})")
        i = self._ridx[role]
        return i * self.dc, (i + 1) * self.dc

    def _flag_index(self, flag: str) -> int:
        if flag not in self.flags:
            raise KeyError(f"неизвестный флаг: {flag} (есть: {self.flags})")
        return len(self.roles) * self.dc + self.flags.index(flag)

    # ---- кодирование / декодирование ----

    def _type_mask(self) -> np.ndarray:
        m = getattr(self, "_tmask", None)
        if m is None:
            m = np.array([str(f).startswith("type:") for f in self.concepts.basis.features], dtype=bool)
            self._tmask = m
        return m

    def _slot_block(self, role: str, value) -> np.ndarray:
        """Блок роли: ГЛАВНОЕ (последнее) слово целиком (с типом) + модификаторы БЕЗ их типа.

        Модификатор не должен менять ТИП слота (иначе «big dog» добавлял бы разряд ``type:property``
        в блок агента, и ``d_p`` прыгало бы до ``q^0``). Тип слота = тип главного слова.
        """
        words = [value] if isinstance(value, str) else list(value)
        if not words:
            return np.zeros(self.dc, dtype=np.int64)
        total = self.concepts.vector(words[-1])              # голова: тип + признаки
        if len(words) > 1:
            mask = self._type_mask()
            for w in words[:-1]:                             # модификаторы: признаки без типа
                cv = self.concepts.vector(w).coords.copy()
                cv[mask] = 0
                total = total + FractalVector(cv, self.q)
        return total.coords

    def role_vector(self, role: str, word) -> FractalVector:
        """Вклад роли: вектор(ы) ``word`` (слово ИЛИ список — сущность + модификаторы) в блок роли."""
        a, b = self._role_slice(role)
        coords = np.zeros(self.dim, dtype=np.int64)
        coords[a:b] = self._slot_block(role, word)
        return FractalVector(coords, self.q)

    def flag_vector(self, flag: str) -> FractalVector:
        """Вклад одного флага (напр. ``question`` = 1)."""
        coords = np.zeros(self.dim, dtype=np.int64)
        coords[self._flag_index(flag)] = 1
        return FractalVector(coords, self.q)

    def encode(self, slots: Dict[str, str], flags: Iterable[str] = ()) -> FractalVector:
        """Собрать фразовый вектор: ``Σ role_block(role) + Σ flag_vector``.

        Значение слота — слово ИЛИ список слов (сущность + модификаторы): блок = сумма векторов.
        """
        coords = np.zeros(self.dim, dtype=np.int64)
        for role, word in slots.items():
            a, b = self._role_slice(role)
            coords[a:b] = self._slot_block(role, word)
        for f in flags:
            coords[self._flag_index(f)] = 1
        return FractalVector(coords, self.q)

    def slot_vector(self, vec: FractalVector, role: str) -> FractalVector:
        """Выделить вклад роли (обратно к ``encode`` / ``role_vector``)."""
        a, b = self._role_slice(role)
        return FractalVector(vec.coords[a:b], self.q)

    def has_flag(self, vec: FractalVector, flag: str) -> bool:
        return bool(int(vec.coords[self._flag_index(flag)]))

    def slots(self, vec: FractalVector) -> Dict[str, FractalVector]:
        """Непустые роли вектора (обратная сборка ``encode``)."""
        out: Dict[str, FractalVector] = {}
        for r in self.roles:
            sv = self.slot_vector(vec, r)
            if not sv.is_zero():
                out[r] = sv
        return out

    # ---- метрика (роль важнее слова) ----

    def distance(self, a: FractalVector, b: FractalVector) -> float:
        """Ролевая метрика = ``max`` по блокам ролей и флагов (ультраметрика сохраняется)."""
        ds = [self.slot_vector(a, r).distance(self.slot_vector(b, r)) for r in self.roles]
        ds += [0.0 if self.has_flag(a, f) == self.has_flag(b, f) else 1.0 for f in self.flags]
        return max(ds) if ds else 0.0

    def valency_distance(self, slots_a: Dict[str, str], slots_b: Dict[str, str],
                         dag=None) -> float:
        """Структурное расстояние **наборов ролей** (валентность) с ролевым DAG (MERU-идея)."""
        from src.role_dag import role_set_distance
        return role_set_distance(slots_a.keys(), slots_b.keys(), dag)
