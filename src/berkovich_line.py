# ==============================================================================
# ФАЙЛ: berkovich_line.py
# НАЗНАЧЕНИЕ: Линия Берковича: точки тип I/II/III, путевая метрика d_B, ультраметрика; soft-версия.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Линия Берковича над Q_p: точки типа I/II/III и путевая метрика (в единицах уровня).

Эта модель закрывает главный разрыв Stage 4: «настоящий» континуум Берковича, а не
только точки типа-1 с straight-through округлением (как в ``padic_opt``).

Точка линии Берковича в этой модели задаётся парой ``(digits, level)``:

  * ``digits`` — адрес (последовательность цифр в базе ``q``) — p-адический центр
    (тип-1 «скелет» ``Z_q``); индекс разряда = уровень ветвления в дереве;
  * ``level`` ``ℓ >= 0`` — уровень абстракции; радиус шара ``r = q ** (-ℓ)``.

Типы точек (по значению ``ℓ``, при ``r = q ** (-ℓ)``):

  * тип **I**   — ``ℓ = +inf`` (``r = 0``), классическая рациональная точка;
  * тип **II**  — ``ℓ`` целое (``r`` в группе значений ``q^Z``), точка ветвления;
  * тип **III** — ``ℓ`` нецелое (``r`` вне ``q^Z``), точка внутри ребра.

Путевая метрика (дерево-метрика). Join имеет радиус ``max(r1, r2, |c1-c2|_q)``; в
единицах уровня ``j = min(ℓ1, ℓ2, firstdiff)``. Тогда

    d_B(p1, p2) = (ℓ1 - j) + (ℓ2 - j) = ℓ1 + ℓ2 - 2 j  >= 0,

что для узлов дерева (``ℓ`` = глубина, адрес = путь от корня) в точности равно
граф-дистанции в дереве, а ``q ** (-j)`` — ультраметрике чтения ``d_p``.

Дифференцируемость: ``ℓ`` — вещественные параметры (гладкие), адреса — целые
(читаются округлением в ``digits()``). В ``soft_*`` адрес представлен вещественным
``theta``, а «первый разряд» заменён **ожидаемым** уровнем ``k_soft``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from src.padic_base import require_prime

__all__ = [
    "BerkovichPoint",
    "center_diff_level",
    "join_level",
    "berkovich_metric",
    "berkovich_ultrametric",
    "soft_first_diff_level",
    "soft_berkovich_metric",
]


def center_diff_level(a: Tuple[int, ...], b: Tuple[int, ...]) -> int:
    """Индекс первого несовпадающего разряда (0 = грубее).

    Адреса могут быть разной длины (узел-предок имеет более короткий адрес):
    если один адрес — префикс другого, возвращается ``min(len(a), len(b))``
    (уровень предка = ``depth(LCA)``); если адреса равны — их длина.
    """
    m = min(len(a), len(b))
    for k in range(m):
        if int(a[k]) != int(b[k]):
            return k
    return m


@dataclass(frozen=True)
class BerkovichPoint:
    """Точка линии Берковича: центр-адрес ``digits`` и уровень ``level`` ``ℓ``."""

    digits: Tuple[int, ...]
    level: float
    q: int = 2

    def __post_init__(self) -> None:
        require_prime(self.q, name="q")      # линия Берковича строится над Q_q, q простое
        if self.level < 0:
            raise ValueError("уровень level должен быть неотрицательным")
        for d in self.digits:
            if not 0 <= int(d) < self.q:
                raise ValueError(f"цифра {d} вне диапазона [0, {self.q})")

    @property
    def radius(self) -> float:
        """Радиус шара ``q ** (-level)``; 0 для точки типа I."""
        return 0.0 if np.isinf(self.level) else float(self.q ** (-self.level))

    @property
    def point_type(self) -> str:
        """'I' (r=0), 'II' (level целое), 'III' (level нецелое)."""
        if np.isinf(self.level):
            return "I"
        return "II" if float(self.level).is_integer() else "III"

    @property
    def is_type_i(self) -> bool:
        return bool(np.isinf(self.level))


def join_level(p1: BerkovichPoint, p2: BerkovichPoint) -> float:
    """Уровень join (младшего общего предка): ``min(ℓ1, ℓ2, firstdiff)``."""
    if p1.q != p2.q:
        raise ValueError("точки должны иметь одну базу q")
    return float(min(p1.level, p2.level, center_diff_level(p1.digits, p2.digits)))


def berkovich_metric(p1: BerkovichPoint, p2: BerkovichPoint) -> float:
    """Путевая метрика ``(ℓ1 - j) + (ℓ2 - j)``; 0, если точки совпали."""
    j = join_level(p1, p2)
    return float((p1.level - j) + (p2.level - j))


def berkovich_ultrametric(p1: BerkovichPoint, p2: BerkovichPoint) -> float:
    """Ультраметрика чтения ``q ** (-j)``; 0, если адреса совпадают."""
    if p1.digits == p2.digits:
        return 0.0
    j = join_level(p1, p2)
    return float(p1.q ** (-j))


# ---- дифференцируемая (мягкая) часть ----

def _k_soft_and_dk(delta: np.ndarray, beta: float):
    """Ожидаемый первый разряд ``k`` и ``dk/d(delta)`` по последней оси.

    ``agree_k = exp(-beta * delta_k^2)``; ``P(k) = (Π_{l<k} agree_l)(1 - agree_k)``;
    ``k = Σ_k k P(k) + D * Π_l agree_l`` (последнее — «различия нет» на уровне ``D``).
    Градиент аналитический (проверяется конечными разностями в тестах).
    """
    delta = np.asarray(delta, dtype=float)
    D = delta.shape[-1]
    agree = np.exp(-beta * delta * delta)
    before = np.ones_like(agree)
    if D > 1:
        before[..., 1:] = np.cumprod(agree, axis=-1)[..., :-1]
    weighted = before * (1.0 - agree)                      # (.., D)
    ks = np.arange(D, dtype=float)
    p_none = np.prod(agree, axis=-1)                       # (..,)
    k = (weighted * ks).sum(axis=-1) + D * p_none
    rev = np.cumsum((weighted * ks)[..., ::-1], axis=-1)[..., ::-1]
    tail = rev - weighted * ks + D * p_none[..., None]     # Σ_{k>m} k P(k) + D p_none
    B_next = np.empty_like(before)                         # B_{m+1} = Π_{l<=m} agree_l
    if D > 1:
        B_next[..., :-1] = before[..., 1:]
    B_next[..., -1] = p_none
    dk = 2.0 * beta * delta * (ks * B_next - tail)
    return k, dk


def soft_first_diff_level(theta_u: np.ndarray, theta_v: np.ndarray, beta: float) -> np.ndarray:
    """Ожидаемый уровень первого разряда (мягкая замена ``center_diff_level``)."""
    return _k_soft_and_dk(np.asarray(theta_u, float) - np.asarray(theta_v, float), beta)[0]


def soft_berkovich_metric(level_u, level_v, k_soft, tau: float):
    """Мягкая ``d_B`` и веса softmin по ``[ℓ_u, ℓ_v, k_soft]``.

    ``j = softmin(ℓ_u, ℓ_v, k_soft)`` (smooth-min, параметр ``tau``);
    ``d = ℓ_u + ℓ_v - 2 j``. Возвращает ``(d, w)``, ``w`` формы ``(..., 3)`` —
    производные ``∂j/∂x`` (нужны для обратного прохода).
    """
    level_u = np.asarray(level_u, dtype=float)
    level_v = np.asarray(level_v, dtype=float)
    k_soft = np.asarray(k_soft, dtype=float)
    x = np.stack([level_u, level_v, k_soft], axis=-1)
    s = np.exp(-x / tau)
    s_sum = s.sum(axis=-1, keepdims=True)
    join = -tau * np.log(s_sum[..., 0])
    d = level_u + level_v - 2.0 * join
    return d, s / s_sum
