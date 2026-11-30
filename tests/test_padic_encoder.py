# ==============================================================================
# ФАЙЛ: test_padic_encoder.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Smoke-тесты обучаемого p-адического энкодера (A1/L1)."""

from collections import deque

import numpy as np
import pytest

from src.padic_encoder import PadicEncoder, merge_encoders, split_encoders


def _balanced_tree(depth):
    edges, frontier, next_idx = [], [0], 1
    for _ in range(depth):
        newf = []
        for p in frontier:
            for _ in range(2):
                edges.append((next_idx, p))
                newf.append(next_idx)
                next_idx += 1
        frontier = newf
    return edges, next_idx


def _mean_soft(enc, pairs):
    U = np.asarray([p[0] for p in pairs])
    V = np.asarray([p[1] for p in pairs])
    d, _ = enc._soft_and_delta(enc.theta, U, V)
    return float(np.mean(d))


def test_hard_distance_values():
    enc = PadicEncoder(n_nodes=4, dim=3, q=5, seed=0)
    enc.theta = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=float)
    assert enc.hard_distance(0, 0) == 0.0
    assert enc.hard_distance(0, 1) == pytest.approx(5 ** -2)   # различие на разряде 2
    assert enc.hard_distance(0, 2) == pytest.approx(5 ** -1)   # разряд 1
    assert enc.hard_distance(0, 3) == pytest.approx(1.0)       # разряд 0
    assert enc.hard_distance(1, 3) == pytest.approx(1.0)


def test_soft_gradient_matches_finite_difference():
    enc = PadicEncoder(n_nodes=3, dim=3, q=2, beta=4.0, seed=0)
    theta = enc.theta
    U = np.array([0, 1])
    V = np.array([2, 0])
    _, gdelta = enc._soft_and_delta(theta, U, V)          # ∂d/∂Δ, Δ = θ_U − θ_V
    eps = 1e-6
    for s in range(2):
        for k in range(3):
            t = theta.copy(); t[U[s], k] += eps
            dp, _ = enc._soft_and_delta(t, U, V)
            t = theta.copy(); t[U[s], k] -= eps
            dm, _ = enc._soft_and_delta(t, U, V)
            numeric = (dp[s] - dm[s]) / (2 * eps)
            assert numeric == pytest.approx(gdelta[s, k], abs=1e-4)


def test_fit_improves_soft_separation():
    edges, n = _balanced_tree(depth=3)                    # 15 узлов
    enc = PadicEncoder(n, dim=5, q=2, seed=0)
    rng = np.random.default_rng(0)
    random_pairs = [(int(a), int(b)) for a, b in rng.integers(0, n, size=(40, 2))]
    enc.fit(edges, negatives=4, epochs=80, lr=0.1, seed=0)
    after = _mean_soft(enc, edges)
    rand = _mean_soft(enc, random_pairs)
    assert np.all(np.isfinite(enc.theta))
    assert after < rand                                   # рёбра ближе случайных пар
    assert enc.loss_history_[-1] < enc.loss_history_[0]   # лосс убывает


def test_fit_with_tie_groups_runs():
    edges, n = _balanced_tree(depth=2)
    enc = PadicEncoder(n, dim=4, q=3, seed=1)
    enc.fit(edges, negatives=3, epochs=20, lr=0.1, seed=1, groups=[[1, 2], [3, 4]])
    assert np.all(np.isfinite(enc.theta))
    assert np.all(np.isfinite(enc.loss_history_))


def test_validation_errors():
    with pytest.raises(ValueError):
        PadicEncoder(0, 3)
    with pytest.raises(ValueError):
        PadicEncoder(5, 0)
    with pytest.raises(ValueError):
        PadicEncoder(5, 3, q=1)
    with pytest.raises(ValueError):
        PadicEncoder(5, 3, q=4)              # составная база (не простое)


def test_merge_encoders_fractal_exact():
    e1 = PadicEncoder(5, dim=3, q=2, seed=0)
    e2 = PadicEncoder(4, dim=3, q=2, seed=1)
    merged, sizes = merge_encoders([e1, e2])
    assert merged.n_nodes == e1.n_nodes + e2.n_nodes
    assert merged.dim == 4 and merged.q == 2
    off2 = sizes[0]
    # I11: внутри группы d_p масштабируется ровно на 1/q (фрактально)
    for i in range(e1.n_nodes):
        for j in range(i + 1, e1.n_nodes):
            assert merged.hard_distance(i, j) == pytest.approx(e1.hard_distance(i, j) / 2.0)
    # между группами d_p = 1 (различие первого разряда)
    for i in range(e1.n_nodes):
        for j in range(e2.n_nodes):
            assert merged.hard_distance(i, off2 + j) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        merge_encoders([PadicEncoder(2, dim=2, q=2), PadicEncoder(2, dim=2, q=3)])


def test_merge_split_roundtrip_encoder():
    e1 = PadicEncoder(5, dim=3, q=2, seed=0)
    e2 = PadicEncoder(4, dim=3, q=2, seed=1)
    merged, sizes = merge_encoders([e1, e2])
    back = split_encoders(merged, sizes)
    assert len(back) == 2
    assert np.allclose(back[0].theta, e1.theta)
    assert np.allclose(back[1].theta, e2.theta)
    assert back[0].dim == 3 and back[0].q == 2 and back[0].n_nodes == 5
    with pytest.raises(ValueError):
        split_encoders(merged, [1, 1])          # sum(sizes) != merged.n_nodes
