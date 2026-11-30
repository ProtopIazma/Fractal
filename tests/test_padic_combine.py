# ==============================================================================
# ФАЙЛ: test_padic_combine.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Тесты общего фрактального оператора (вариант 1): восстановление, экономия, вывод."""

import numpy as np
import pytest

from src.ontology_io import Ontology
from src.padic_combine import (
    SharedCombine,
    address_coords,
    children_aggregate_pairs,
    derive_internal,
)
from src.padic_object import build_padic_tree


def _tree():
    onto = Ontology(
        name="t",
        node_ids=("a", "b", "c", "d", "e"),
        labels={k: (k,) for k in "abcde"},
        parents={"a": (), "b": ("a",), "c": ("a",), "d": ("b",), "e": ("b",)},
    )
    return build_padic_tree(onto)


def _balanced(depth):
    onto_nodes, parents, nxt, frontier = ["r"], {"r": ()}, 1, ["r"]
    for _ in range(depth):
        nf = []
        for p in frontier:
            for _ in range(2):
                nid = f"n{nxt:03d}"
                onto_nodes.append(nid); parents[nid] = (p,); nf.append(nid); nxt += 1
        frontier = nf
    return Ontology(name="bal", node_ids=tuple(onto_nodes),
                    labels={n: (n,) for n in onto_nodes}, parents=parents)


def test_shared_combine_recovers_linear_map():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4))
    Wt = rng.normal(size=(4, 4))
    b = rng.normal(size=4)
    Y = X @ Wt.T + b
    sc = SharedCombine(dim=4, q=2).fit(X, Y)
    assert sc.residual(X, Y) < 1e-6
    assert np.allclose(sc.W, Wt, atol=1e-6)
    assert np.allclose(sc.b, b, atol=1e-6)


def test_generalization_on_held_out_rows():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 5))
    Wt = rng.normal(size=(5, 5))
    b = rng.normal(size=5)
    Y = X @ Wt.T + b
    sc = SharedCombine(dim=5).fit(X[:30], Y[:30])         # обучение на части
    assert sc.residual(X[30:], Y[30:]) < 1e-6              # обобщение на отложенные
    assert sc.n_params == 5 * 5 + 5


def test_address_coords_and_pairs():
    t = _tree()
    coords = address_coords(t)
    assert coords.shape == (t.n_nodes, t.max_depth)
    assert np.allclose(coords[0], 0.0)                     # корень — нули
    X, Y = children_aggregate_pairs(t)
    internal = sum(1 for c in t.children if c)
    assert X.shape == (internal, t.max_depth)
    assert Y.shape == (internal, t.max_depth)


def test_derive_internal_shape_and_range():
    t = _tree()
    sc = SharedCombine(dim=t.max_depth, q=2)
    ix = t.index()
    d = derive_internal(t, sc, ix["a"])                    # узел 'a' имеет детей b, c
    assert d.shape == (t.max_depth,)
    assert np.all((0 <= d) & (d < 2))
    with pytest.raises(ValueError):
        derive_internal(t, sc, ix["d"])                    # 'd' — лист


def test_params_economy():
    t = build_padic_tree(_balanced(depth=3))               # 15 узлов, D=3
    internal = sum(1 for c in t.children if c)
    sc = SharedCombine(dim=t.max_depth)
    per_node = internal * t.max_depth
    assert sc.n_params == t.max_depth ** 2 + t.max_depth
    assert sc.n_params < per_node                          # ядро дешевле per-node


def test_children_aggregate_pairs_subset():
    t = _tree()
    ix = t.index()
    X, Y = children_aggregate_pairs(t, nodes={ix["a"]})    # только узел 'a'
    assert X.shape == (1, t.max_depth)
    assert np.allclose(Y[0], address_coords(t)[ix["a"]])
