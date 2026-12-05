# ==============================================================================
# ФАЙЛ: fractal_vector.py
# НАЗНАЧЕНИЕ: Фрактальная векторная алгебра: точные +/- на Z_q^D, снап из R^D, ультраметрика.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — docs/SPEC_VECTORS.md.
# ==============================================================================
"""Фрактальный вектор: элемент ``Z_q^D`` с ТОЧНОЙ и ОБРАТИМОЙ алгеброй.

Мотивация (``docs/SPEC_VECTORS.md``): слово/предложение — не «номер узла», а вектор,
с которым можно делать операции, и операции обратимы::

    |человек| + |мужской_пол| = |мужчина|,   |мужчина| − |мужской_пол| = |человек|.

Чтобы это было ТОЧНО (а не приблизительно, как во float-``R^D``), координаты — цифры
в базе ``q`` (простое): сложение/вычитание **покоординатные mod q**, т.е. абелева
группа ``(Z/q)^D``. Метрика чтения — ультраметрика «первый различающийся разряд»::

    d_p(x, y) = 0, если x == y, иначе q ** (−v_q(x − y)),

где ``v_q(x − y)`` — индекс первого различающегося разряда (0 = старший). Это ТА ЖЕ
``d_p``, что в ``berkovich_line``/``padic_object`` ⇒ геометрия дерева Берковича и
групповая алгебра согласованы: расстояние = «норма разности».

Обучение идёт в ``R^D`` (гладкий градиент), затем — канонизация ``snap`` в ``Z_q^D``
(аналог Γ_p-снапа из ``padic_growth``); на каноническом представителе операции точны.
"""
from __future__ import annotations

import hashlib
from typing import Iterable, Tuple

import numpy as np

from src.padic_base import require_prime

__all__ = ["FractalVector", "FractalSpace", "snap"]


def _as_coords(coords, q: int) -> np.ndarray:
    return np.mod(np.asarray(coords, dtype=np.int64).ravel(), int(q))


class FractalVector:
    """Вектор-элемент ``Z_q^D``: точные ``+``/``−`` (mod q) и ультраметрика чтения."""

    __slots__ = ("q", "_coords")

    def __init__(self, coords, q: int):
        self.q = require_prime(q, name="q")
        self._coords = _as_coords(coords, self.q)

    @property
    def coords(self) -> np.ndarray:
        return self._coords

    @property
    def dim(self) -> int:
        return int(self._coords.size)

    def _check(self, other: "FractalVector") -> None:
        if not isinstance(other, FractalVector):
            raise TypeError("операнд должен быть FractalVector")
        if other.q != self.q or other.dim != self.dim:
            raise ValueError("векторы должны иметь одну базу q и размерность")

    # ---- групповая алгебра (точная, обратимая) ----

    def __add__(self, other: "FractalVector") -> "FractalVector":
        self._check(other)
        return FractalVector(self._coords + other._coords, self.q)

    def __sub__(self, other: "FractalVector") -> "FractalVector":
        self._check(other)
        return FractalVector(self._coords - other._coords, self.q)

    def __neg__(self) -> "FractalVector":
        return FractalVector(-self._coords, self.q)

    def __radd__(self, other):
        if other == 0:                       # поддержка sum(iterable)
            return self
        return self.__add__(other)

    def __eq__(self, other) -> bool:
        return (isinstance(other, FractalVector) and self.q == other.q
                and self.dim == other.dim
                and bool(np.array_equal(self._coords, other._coords)))

    def __hash__(self) -> int:
        return hash((self.q, self.dim, tuple(int(x) for x in self._coords)))

    def is_zero(self) -> bool:
        return not bool(np.any(self._coords))

    def support(self) -> Tuple[int, ...]:
        """Индексы ненулевых разрядов (носитель суперпозиции)."""
        return tuple(int(i) for i in np.flatnonzero(self._coords))

    # ---- метрика чтения ----

    def vq(self, other: "FractalVector") -> int:
        """``v_q(x − y)`` — индекс первого различающегося разряда; ``dim`` если равны.

        Соглашение как у ``berkovich_line.center_diff_level`` (``dim`` = «различий нет»).
        """
        self._check(other)
        diff = np.flatnonzero(self._coords != other._coords)
        return self.dim if diff.size == 0 else int(diff[0])

    def distance(self, other: "FractalVector") -> float:
        """Ультраметрика чтения ``q ** (−v_q(x − y))``; ``0`` если равны."""
        j = self.vq(other)
        return 0.0 if j >= self.dim else float(self.q ** (-j))

    def __repr__(self) -> str:
        return f"FractalVector(q={self.q}, {tuple(int(x) for x in self._coords)})"


class FractalSpace:
    """Пространство ``Z_q^D``: конструкторы векторов (ноль, one-hot, генераторы, снап)."""

    def __init__(self, dim: int, q: int):
        if dim <= 0:
            raise ValueError("dim должен быть положительным")
        self.dim = int(dim)
        self.q = require_prime(q, name="q")

    def zero(self) -> FractalVector:
        return FractalVector(np.zeros(self.dim, dtype=np.int64), self.q)

    def onehot(self, i: int) -> FractalVector:
        """Единичный вектор ``e_i`` (базис: точная суперпозиция без интерференции)."""
        if not 0 <= int(i) < self.dim:
            raise ValueError(f"индекс {i} вне [0, {self.dim})")
        v = np.zeros(self.dim, dtype=np.int64)
        v[int(i)] = 1
        return FractalVector(v, self.q)

    def generator(self, name: str, seed: int = 0) -> FractalVector:
        """Детерминированный плотный генератор из имени (sha256) — для обучения/признаков."""
        need, out, ctr = self.dim, [], 0
        while len(out) < need:
            dig = hashlib.sha256(f"{seed}:{name}:{ctr}".encode("utf-8")).digest()
            out.extend(int(b) % self.q for b in dig)
            ctr += 1
        return FractalVector(np.asarray(out[:need], dtype=np.int64), self.q)

    def snap(self, theta) -> FractalVector:
        """Канонизация ``R^D -> Z_q^D``: ``rint(theta) mod q`` (аналог Γ_p-снапа)."""
        arr = np.rint(np.asarray(theta, dtype=float)).astype(np.int64).ravel()
        if arr.size != self.dim:
            raise ValueError(f"theta имеет размер {arr.size}, ожидалось {self.dim}")
        return FractalVector(arr, self.q)

    def sum(self, vectors: Iterable[FractalVector]) -> FractalVector:
        """Сумма векторов (суперпозиция) в ``Z_q^D``."""
        total = self.zero()
        for v in vectors:
            total = total + v
        return total


def snap(theta, q: int) -> np.ndarray:
    """Функциональная канонизация ``R^D -> Z_q^D`` (возвращает цифры в ``[0, q)``)."""
    return _as_coords(np.rint(np.asarray(theta, dtype=float)).astype(np.int64),
                      require_prime(q, name="q"))
