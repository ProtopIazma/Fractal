# ==============================================================================
# ФАЙЛ: test_baselines.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Smoke-тесты baselines (Stage 4): Poincaré (numpy) + простые ориентиры."""

import numpy as np
import pytest

from src.baselines import (
    PoincareEmbedding,
    cooccurrence_embedding,
    euclidean_distance_matrix,
    mean_pair_distance,
    onehot_embedding,
    poincare_distance,
    random_embedding,
)


def test_poincare_distance_basic():
    u = np.array([0.0, 0.0])
    v = np.array([0.3, -0.2])
    assert poincare_distance(u, u) == pytest.approx(0.0, abs=1e-9)
    assert poincare_distance(u, v) > 0.0
    assert poincare_distance(u, v) == pytest.approx(poincare_distance(v, u))
    assert np.isfinite(poincare_distance(u, v))


def test_poincare_embeddings_in_ball():
    emb = PoincareEmbedding(n_nodes=8, dim=2, seed=0)
    assert np.all(np.linalg.norm(emb.emb, axis=1) < 1.0)


def test_poincare_fit_separates_star():
    # звезда: центр 0 соединён с листьями 1..5
    edges = [(i, 0) for i in range(1, 6)]
    emb = PoincareEmbedding(n_nodes=6, dim=5, seed=0)
    emb.fit(edges, negatives=3, epochs=400, lr=0.05, seed=0)
    assert np.all(np.isfinite(emb.emb))
    assert np.all(np.linalg.norm(emb.emb, axis=1) < 1.0)
    dm = emb.distance_matrix()
    center_leaf = float(np.mean([dm[0, i] for i in range(1, 6)]))
    leaf_leaf = float(np.mean([dm[i, j] for i in range(1, 6) for j in range(i + 1, 6)]))
    # в гиперболике центр должен быть ближе к листьям, чем листья друг к другу
    assert center_leaf < leaf_leaf
    assert np.isfinite(emb.loss_history_).all()


def test_riemann_grad_matches_finite_difference():
    from src.baselines import _riemann_grad_d

    rng = np.random.default_rng(0)
    u = rng.normal(size=3) * 0.2
    v = rng.normal(size=3) * 0.2
    gu, _ = _riemann_grad_d(u, v)
    alpha = 1.0 - float(np.dot(u, u))          # ∇^R = (α²/4)·∇^E
    eps = 1e-6
    numeric = np.zeros(3)
    for k in range(3):
        e = np.zeros(3)
        e[k] = eps
        numeric[k] = (poincare_distance(u + e, v) - poincare_distance(u - e, v)) / (2 * eps)
    assert np.allclose((alpha ** 2 / 4.0) * numeric, gu, atol=1e-4)


def test_onehot_and_euclid():
    dm = euclidean_distance_matrix(onehot_embedding(3))
    assert dm.shape == (3, 3)
    assert dm[0, 1] == pytest.approx(np.sqrt(2.0))
    assert dm[0, 0] == pytest.approx(0.0)


def test_cooccurrence_embedding_shape():
    edges = [(1, 0), (2, 0), (3, 1)]
    emb = cooccurrence_embedding(n_nodes=4, edges=edges, dim=2, seed=0)
    assert emb.shape[0] == 4
    assert emb.shape[1] <= 3


def test_random_embedding_and_mean_pair():
    emb = random_embedding(n_nodes=5, dim=4, seed=1)
    dm = euclidean_distance_matrix(emb)
    assert dm.shape == (5, 5)
    assert mean_pair_distance(dm) > 0.0
    assert mean_pair_distance(np.zeros((1, 1))) == 0.0
