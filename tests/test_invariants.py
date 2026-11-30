# ==============================================================================
# ФАЙЛ: test_invariants.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Инварианты Stage 4 (главный критерий): фрактальность, параллельная декомпозиция, слияние.

Проверяем на структурном объекте `PadicTree`:
  * I11 фрактальность: слияние под новый корень = масштабирование всех d_p ровно на 1/q;
  * I12 точная декомпозиция: merge независимо построенных поддеревьев == построение общего;
  * I13 слияние сохраняет отношения предок/потомок.
"""

import numpy as np
import pytest

from src.ontology_io import Ontology
from src.padic_object import build_padic_tree, merge_trees, split_tree


def _onto1():
    return Ontology(
        name="t1",
        node_ids=("a", "b", "c", "d", "e", "f"),
        labels={k: (k,) for k in "abcdef"},
        parents={"a": (), "b": ("a",), "c": ("a",), "d": ("b",), "e": ("b",), "f": ("c",)},
    )


def _onto2():
    return Ontology(
        name="t2",
        node_ids=("x", "y", "z"),
        labels={k: (k,) for k in "xyz"},
        parents={"x": (), "y": ("x",), "z": ("x",)},
    )


def test_merge_scales_all_distances_uniformly():
    """I11: слияние под новый корень умножает все d_p ровно на 1/q (фрактальное масштабирование)."""
    t = build_padic_tree(_onto1())
    m = merge_trees([t])
    off = 1                       # t-й узел i -> индекс i+1 в m
    assert m.n_nodes == t.n_nodes + 1
    assert m.q == t.q
    for i in range(t.n_nodes):
        for j in range(i + 1, t.n_nodes):
            assert m.d_p(i + off, j + off) == pytest.approx(t.d_p(i, j) / t.q)


def test_fractality_repeated_scaling():
    """I11: k-кратное слияние масштабирует d_p на q^-k (самоподобие по q^Z)."""
    t0 = build_padic_tree(_onto1())
    ix = t0.index()
    base = t0.d_p(ix["b"], ix["d"])
    t = t0
    for k in range(1, 4):
        t = merge_trees([t])
        off = t.n_nodes - t0.n_nodes
        assert t.d_p(ix["b"] + off, ix["d"] + off) == pytest.approx(base / t.q ** k)


def test_merge_preserves_ancestor_relations():
    """I13: слияние сохраняет отношения предок/потомок (со сдвигом корня)."""
    t = build_padic_tree(_onto1())
    m = merge_trees([t])
    off = 1
    for u in range(t.n_nodes):
        for v in range(t.n_nodes):
            assert m.is_ancestor(u + off, v + off) == t.is_ancestor(u, v)


def test_parallel_decomposition_equals_building_together():
    """I12: merge независимо построенных поддеревьев == построение общей онтологии (точно)."""
    t1 = build_padic_tree(_onto1(), synthetic_root=False)   # корень 'a'
    t2 = build_padic_tree(_onto2(), synthetic_root=False)   # корень 'x'
    merged = merge_trees([t1, t2])

    combined = Ontology(
        name="comb",
        node_ids=("a", "b", "c", "d", "e", "f", "x", "y", "z"),
        labels={k: (k,) for k in "abcdefxyz"},
        parents={"a": (), "b": ("a",), "c": ("a",), "d": ("b",), "e": ("b",), "f": ("c",),
                 "x": (), "y": ("x",), "z": ("x",)},
    )
    whole = build_padic_tree(combined)

    mi, wi = merged.index(), whole.index()
    ids = list(combined.node_ids)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            u, v = ids[i], ids[j]
            assert merged.d_p(mi[u], mi[v]) == pytest.approx(whole.d_p(wi[u], wi[v]))
            assert merged.is_ancestor(mi[u], mi[v]) == whole.is_ancestor(wi[u], wi[v])


def test_merge_under_shared_root_is_exact_for_disjoint():
    """Точная декомпозиция: узлы из разных деревьев дают d_p = q^0 = 1 (LCA = новый корень)."""
    t1 = build_padic_tree(_onto1())
    t2 = build_padic_tree(_onto2())
    m = merge_trees([t1, t2])
    ix = m.index()
    assert m.d_p(ix["d"], ix["y"]) == pytest.approx(1.0)
    assert not m.is_ancestor(ix["d"], ix["y"])


def test_merge_split_roundtrip_tree():
    """merge ↔ split: разбор слитого дерева возвращает исходные поддеревья точно."""
    a = build_padic_tree(_onto1(), synthetic_root=False)
    b = build_padic_tree(_onto2(), synthetic_root=False)
    m = merge_trees([a, b])
    assert len(m.children[0]) == 2
    for g, orig in enumerate([a, b]):
        s = split_tree(m, g)
        assert s.ids == orig.ids
        assert s.q == orig.q
        assert s.parent == orig.parent
        for i in range(orig.n_nodes):
            for j in range(i + 1, orig.n_nodes):
                assert s.d_p(i, j) == pytest.approx(orig.d_p(i, j))
                assert s.is_ancestor(i, j) == orig.is_ancestor(i, j)
    with pytest.raises(ValueError):
        split_tree(m, 5)


def test_reading_metric_matches_optimization_metric():
    """Согласованность d_B (цель обучения) и d_p (метрика чтения) на узлах дерева.

    При ``θ`` = адреса, ``ℓ`` = глубины (capability-режим):
      * ``d_B(u,v) == graph_dist(u,v)`` (цель обучения воспроизводится точно);
      * ``j = (ℓu + ℓv − d_B)/2 == depth(LCA)`` (уровень LCA восстанавливается);
      * ``q^(−j) == d_p(u,v)`` — метрика чтения согласована с метрикой оптимизации;
      * ``encoder.dp_fn()(u,v) == PadicTree.d_p(u,v)`` — чтение энкодера = d_p дерева.
    """
    from src.berkovich_encoder import BerkovichEncoder, tree_targets

    t = build_padic_tree(_onto1())
    n = t.n_nodes
    enc = BerkovichEncoder(n, dim=max(2, t.max_depth), q=t.q, seed=0)
    enc.init_from_addresses([t.address(i) for i in range(n)],
                            [t.depth(i) for i in range(n)])
    pairs = np.array([[i, j] for i in range(n) for j in range(i + 1, n)])
    targets = tree_targets(t, pairs)
    dp = enc.dp_fn()
    for k, (i, j) in enumerate(pairs):
        i, j = int(i), int(j)
        dB = enc.hard_distance(i, j)
        assert dB == pytest.approx(targets[k])                       # d_B == граф-дистанция
        j_level = (t.depth(i) + t.depth(j) - dB) / 2.0
        assert j_level == pytest.approx(t.lca_depth(i, j))           # j = depth(LCA)
        assert t.q ** (-j_level) == pytest.approx(t.d_p(i, j))       # d_p = q^(−j)
        assert dp(i, j) == pytest.approx(t.d_p(i, j))                # чтение == d_p дерева
