# ==============================================================================
# ФАЙЛ: test_padic_recursive.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Тесты рекурсивного энкодера «листья + общее ядро» (вариант 1)."""

import numpy as np
import pytest

from src.ontology_io import Ontology
from src.padic_object import build_padic_tree
from src.padic_recursive import RecursivePadicEncoder, _soft_and_delta


def _balanced(depth):
    nodes, parents, nxt, frontier = ["r"], {"r": ()}, 1, ["r"]
    for _ in range(depth):
        nf = []
        for p in frontier:
            for _ in range(2):
                nid = f"n{nxt:03d}"
                nodes.append(nid); parents[nid] = (p,); nf.append(nid); nxt += 1
        frontier = nf
    return Ontology(name="bal", node_ids=tuple(nodes),
                    labels={n: (n,) for n in nodes}, parents=parents)


def _tree(depth=3):
    return build_padic_tree(_balanced(depth))


def _mean_soft(enc, pairs):
    c = enc.coords()
    U = np.asarray([p[0] for p in pairs]); V = np.asarray([p[1] for p in pairs])
    d, _ = _soft_and_delta(c[U], c[V], enc.q, enc.beta)
    return float(np.mean(d))


def test_params_economy():
    t = _tree(3)                                   # 15 узлов, 8 листьев
    enc = RecursivePadicEncoder(t, dim=3, q=2, seed=0)
    n_leaves = len(enc.leaves)
    assert n_leaves == 8
    assert enc.n_params == n_leaves * 3 + 3 * 3 + 3
    assert enc.n_params < t.n_nodes * 3            # листья + ядро дешевле flat


def test_leaf_coords_equal_theta():
    t = _tree(2)
    enc = RecursivePadicEncoder(t, dim=4, q=2, seed=1)
    c = enc.coords()
    for slot, node in enumerate(enc.leaves):
        assert np.allclose(c[node], enc.theta_leaf[slot])


def test_internal_nodes_derived_from_children():
    t = _tree(2)
    enc = RecursivePadicEncoder(t, dim=3, q=2, seed=0)
    enc.W = np.eye(3); enc.b = np.zeros(3)         # coord(v) = mean(children)
    c = enc.coords()
    root = 0
    kids = list(t.children[root])
    assert np.allclose(c[root], c[kids].mean(axis=0))
    for v in range(t.n_nodes):
        if t.children[v]:
            assert np.allclose(c[v], c[list(t.children[v])].mean(axis=0))


def test_fit_reduces_loss_and_separates():
    t = _tree(3)
    edges = t.edges()
    enc = RecursivePadicEncoder(t, dim=5, q=2, seed=0)
    rng = np.random.default_rng(0)
    rp = [(int(a), int(b)) for a, b in rng.integers(0, t.n_nodes, size=(40, 2))]
    enc.fit(edges, negatives=4, epochs=120, lr=0.1, seed=0)
    assert np.all(np.isfinite(enc.theta_leaf)) and np.all(np.isfinite(enc.W))
    assert _mean_soft(enc, edges) < _mean_soft(enc, rp)
    assert enc.loss_history_[-1] < enc.loss_history_[0]


def test_dist_fn_basic():
    t = _tree(2)
    enc = RecursivePadicEncoder(t, dim=3)
    d = enc.dist_fn()
    assert d(0, 0) == 0.0
    for i in range(t.n_nodes):
        for j in range(t.n_nodes):
            assert np.isfinite(d(i, j)) and d(i, j) >= 0.0
