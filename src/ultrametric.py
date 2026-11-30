# ==============================================================================
# ФАЙЛ: ultrametric.py
# НАЗНАЧЕНИЕ: Ультраметрика «первый несовпадающий разряд»: lca_level, ultra_dist.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Ультраметрика "первый несовпадающий разряд" на p-адических цифрах.

``p`` — база p-адики: обязана быть **простым** числом (см. ``src/padic_base.py``);
цифры лежат в ``{0, ..., p-1}``. Историческая ``4`` (2 бита на цифру) была радиксом,
а не полем вычетов; при составном ``p`` оценка ``v_p`` не мультипликативна.
"""

from __future__ import annotations

import numpy as np

from src.padic_base import require_prime


def _as_1d_pair(v1: np.ndarray, v2: np.ndarray, name1: str, name2: str):
    """Приводит пару входов к 1D-массивам и проверяет базовые инварианты."""
    a = np.asarray(v1)
    b = np.asarray(v2)
    for value, name in ((a, name1), (b, name2)):
        if value.ndim != 1:
            raise ValueError(f"{name} должен быть одномерным массивом")
        if value.size == 0:
            raise ValueError(f"{name} не должен быть пустым")
    if a.shape != b.shape:
        raise ValueError(
            f"длины должны совпадать: {name1}={a.shape[0]}, {name2}={b.shape[0]}"
        )
    return a, b


def _check_digits(values: np.ndarray, name: str, p: int) -> None:
    """Проверяет, что все значения лежат в ``{0, ..., p-1}``."""
    if not np.all((values >= 0) & (values < p)):
        raise ValueError(f"{name}: значения должны лежать в {{0,...,{p - 1}}}")


def lca_level(q1: np.ndarray, q2: np.ndarray) -> int:
    """
    Индекс первого несовпадающего разряда (0 = самый грубый уровень).

    q1, q2 — 1D int-массивы одинаковой длины N со значениями в {0, ..., p-1}.
    Если векторы совпали полностью — возвращает N. База здесь не нужна: диапазон
    цифр проверяется в ``ultra_dist`` (там известна ``p``).
    """
    a, b = _as_1d_pair(q1, q2, "q1", "q2")
    mismatch = np.flatnonzero(a != b)
    if mismatch.size == 0:
        return int(a.shape[0])
    return int(mismatch[0])


def ultra_dist(q1: np.ndarray, q2: np.ndarray, p: int) -> float:
    """
    p-адическая ультраметрика ``p ** (-lca_level(q1, q2))``; 0 при полном совпадении.

    ``p`` — простое (база p-адики); цифры обоих адресов лежат в ``{0, ..., p-1}``.
    """
    require_prime(p, name="p")
    a, b = _as_1d_pair(q1, q2, "q1", "q2")
    _check_digits(a, "q1", p)
    _check_digits(b, "q2", p)
    level = lca_level(a, b)
    if level == a.shape[0]:
        return 0.0
    return float(int(p) ** (-level))


def ultra_dist_soft(rho1: np.ndarray, rho2: np.ndarray,
                    tertiles: np.ndarray, p: int) -> float:
    """
    Ультраметрика на ρ без жёсткого квантования (база ``p`` — простое).

    rho1, rho2 — 1D float-массивы длины N со значениями в [0,1].
    tertiles — массив формы (N, 3) с порогами по уровням.
    Для каждого уровня k: bucket(v) = число порогов tertiles[k], которые < v.
    Первый уровень k с разными bucket'ами даёт p ** (-k); иначе — 0.0.
    """
    require_prime(p, name="p")
    a, b = _as_1d_pair(rho1, rho2, "rho1", "rho2")
    thresholds = np.asarray(tertiles, dtype=float)
    if thresholds.ndim != 2 or thresholds.shape != (a.shape[0], 3):
        raise ValueError(f"tertiles должен иметь форму ({a.shape[0]}, 3)")
    for level in range(a.shape[0]):
        bucket_a = int(np.sum(thresholds[level] < a[level]))
        bucket_b = int(np.sum(thresholds[level] < b[level]))
        if bucket_a != bucket_b:
            return float(int(p) ** (-level))
    return 0.0


def ultra_dist_truncated(q1: np.ndarray, q2: np.ndarray, T: int,
                         p: int) -> float:
    """
    Ультраметрика с обрезкой дерева на уровне T (база ``p`` — простое).

    Уровень первого несовпадения заменяется на min(lca_level, T), поэтому
    различия глубже T не учитываются. T=0 → 0.0 (все точки в одном бакете),
    полностью совпавшие векторы → 0.0 при любом T, T=N → ultra_dist.
    """
    require_prime(p, name="p")
    if T < 0:
        raise ValueError("T должен быть неотрицательным")
    a, b = _as_1d_pair(q1, q2, "q1", "q2")
    _check_digits(a, "q1", p)
    _check_digits(b, "q2", p)
    level = lca_level(a, b)
    if T == 0 or level == a.shape[0]:
        return 0.0
    return float(int(p) ** (-min(level, T)))
