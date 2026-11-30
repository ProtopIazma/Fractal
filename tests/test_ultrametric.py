# ==============================================================================
# ФАЙЛ: test_ultrametric.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Тесты ультраметрики (база ``p`` — ПРОСТОЕ; здесь ``P = 5``)."""

import numpy as np
import pytest

from src.ultrametric import (
    lca_level,
    ultra_dist,
    ultra_dist_soft,
    ultra_dist_truncated,
)

N = 8
P = 5                                     # простое (база p-адики); не 4 (= 2^2)


def _random_digits(rng, n=N):
    return rng.integers(0, P, size=n)


def test_identical_vectors():
    rng = np.random.default_rng(0)
    for _ in range(100):
        q = _random_digits(rng)
        assert lca_level(q, q.copy()) == N
        assert ultra_dist(q, q.copy(), P) == 0.0


def test_symmetry():
    rng = np.random.default_rng(1)
    for _ in range(100):
        q1 = _random_digits(rng)
        q2 = _random_digits(rng)
        assert ultra_dist(q1, q2, P) == ultra_dist(q2, q1, P)


def test_first_diff_level():
    q1 = np.array([0, 1, 2, 3, 0, 0, 0, 0])
    q2 = np.array([0, 1, 2, 3, 1, 0, 0, 0])
    assert lca_level(q1, q2) == 4
    assert ultra_dist(q1, q2, P) == pytest.approx(P ** -4)


def test_ultrametric_inequality():
    rng = np.random.default_rng(2)
    for _ in range(1000):
        x = _random_digits(rng)
        y = _random_digits(rng)
        z = _random_digits(rng)
        d_xy = ultra_dist(x, y, P)
        assert d_xy <= max(ultra_dist(x, z, P), ultra_dist(z, y, P)) + 1e-12


def test_ultra_dist_soft():
    tertiles = np.tile(np.array([0.25, 0.5, 0.75]), (N, 1))
    rho1 = np.full(N, 0.1)
    rho2 = rho1.copy()
    rho2[3] = 0.9
    assert ultra_dist_soft(rho1, rho2, tertiles, P) == pytest.approx(P ** -3)
    assert ultra_dist_soft(rho1, rho1.copy(), tertiles, P) == 0.0


def test_errors():
    with pytest.raises(ValueError):
        lca_level(np.array([], dtype=int), np.array([], dtype=int))
    with pytest.raises(ValueError):
        ultra_dist(np.array([0, 1]), np.array([0]), P)
    with pytest.raises(ValueError):                       # цифра вне [0, P)
        ultra_dist(np.array([0, P]), np.array([0, 1]), P)
    with pytest.raises(ValueError):                       # составная база недопустима
        ultra_dist(np.array([0, 1]), np.array([0, 1]), 4)
    with pytest.raises(ValueError):
        ultra_dist_soft(np.array([]), np.array([]), np.zeros((0, 3)), P)
    with pytest.raises(ValueError):
        ultra_dist_soft(np.array([0.1, 0.2]), np.array([0.1]), np.zeros((2, 3)), P)


def test_truncated_matches_full_at_T_eq_N():
    rng = np.random.default_rng(7)
    for _ in range(100):
        q1 = _random_digits(rng)
        q2 = _random_digits(rng)
        assert ultra_dist_truncated(q1, q2, T=N, p=P) == ultra_dist(q1, q2, P)


def test_truncated_T_zero_is_zero():
    rng = np.random.default_rng(8)
    for _ in range(100):
        q1 = _random_digits(rng)
        q2 = _random_digits(rng)
        assert ultra_dist_truncated(q1, q2, T=0, p=P) == 0.0


def test_truncated_monotone():
    rng = np.random.default_rng(9)
    for _ in range(1000):
        q1 = _random_digits(rng)
        q2 = _random_digits(rng)
        lca = lca_level(q1, q2)
        for T1 in range(1, N):
            for T2 in range(T1 + 1, N + 1):
                if lca > T1:
                    assert ultra_dist_truncated(
                        q1, q2, T1, P
                    ) >= ultra_dist_truncated(q1, q2, T2, P)
