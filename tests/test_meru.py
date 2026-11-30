# ==============================================================================
# ФАЙЛ: test_meru.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Тесты MERU-конусов: grad-check и транзитивный частичный порядок (цепочка)."""

import numpy as np
import pytest

from src.meru import MERUEmbedding


def _score(emb, alpha, P, C):
    xp, xc = emb[P], emb[C]
    u, w = xp, xc - xp
    nu = np.linalg.norm(u, axis=1)
    nw = np.linalg.norm(w, axis=1)
    return np.sum(u * w, axis=1) / (nu * nw) - np.cos(alpha[P])


def test_score_grads_match_finite_difference():
    m = MERUEmbedding(6, dim=3, seed=0)
    P = np.array([0, 1, 2])
    C = np.array([3, 4, 5])
    _, gP, gC, gaP = m._score_and_grads(P, C)
    emb, alpha = m.emb.copy(), m.alpha.copy()
    eps = 1e-6
    for r in range(3):
        for k in range(3):
            e = emb.copy(); e[P[r], k] += eps
            sp = _score(e, alpha, P, C)[r]
            e = emb.copy(); e[P[r], k] -= eps
            sm = _score(e, alpha, P, C)[r]
            assert (sp - sm) / (2 * eps) == pytest.approx(gP[r, k], abs=1e-5)
            e = emb.copy(); e[C[r], k] += eps
            sp = _score(e, alpha, P, C)[r]
            e = emb.copy(); e[C[r], k] -= eps
            sm = _score(e, alpha, P, C)[r]
            assert (sp - sm) / (2 * eps) == pytest.approx(gC[r, k], abs=1e-5)
        a = alpha.copy(); a[P[r]] += eps
        sp = _score(emb, a, P, C)[r]
        a = alpha.copy(); a[P[r]] -= eps
        sm = _score(emb, a, P, C)[r]
        assert (sp - sm) / (2 * eps) == pytest.approx(gaP[r], abs=1e-5)


def test_chain_partial_order_generalizes():
    # рёбра (child, parent): 1<-0, 2<-1, 3<-2, 4<-3  => 0 — предок всех
    edges = [(1, 0), (2, 1), (3, 2), (4, 3)]
    m = MERUEmbedding(5, dim=4, seed=0, alpha_min=0.6, alpha_max=1.2)
    m.fit(edges, negatives=3, epochs=400, lr=0.1, seed=0)
    assert np.all(np.isfinite(m.emb)) and np.all(np.linalg.norm(m.emb, axis=1) < 1.0)
    # предок vs потомок: score(ancestor, descendant) > score(descendant, ancestor)
    assert m.score(0, 4) > m.score(4, 0)
    assert m.score(0, 2) > m.score(2, 0)          # транзитивность (это ребро не показывали)
    assert m.loss_history_[-1] < m.loss_history_[0]
