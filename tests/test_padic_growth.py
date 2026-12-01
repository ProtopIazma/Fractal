# ==============================================================================
# ФАЙЛ: test_padic_growth.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Тесты роста p-адического дерева: Γ_p-релаксация, восстановление структуры, MDL."""

import numpy as np
import pytest

from src.ontology_io import Ontology
from src.padic_growth import gamma_snap, grow_tree, growth_cost
from src.padic_object import build_padic_tree
from src.stage4_eval import spearman


def _btree(q, depth):
    n = (q ** (depth + 1) - 1) // (q - 1)
    parents = [-1] + [(i - 1) // q for i in range(1, n)]
    return Ontology(name="bt", node_ids=tuple(str(i) for i in range(n)),
                    labels={str(i): (str(i),) for i in range(n)},
                    parents={str(i): (() if parents[i] == -1 else (str(parents[i]),))
                             for i in range(n)})


def test_gamma_snap_to_type_ii():
    assert list(gamma_snap([0.0, 1.4, 2.6, 3.0])) == [0.0, 1.0, 3.0, 3.0]
    assert np.all(gamma_snap(np.linspace(0, 5, 20)) == np.rint(np.linspace(0, 5, 20)))


def _naive_dp(node_sets, parent, m, q, ell=0.0):
    """Наивная (эталонная) реализация: для каждой пары — самый глубокий общий узел."""
    nv = len(node_sets)
    depth = [0] * nv
    for v in range(nv):
        if parent[v] != -1:
            depth[v] = depth[parent[v]] + 1
    is_leaf = [True] * nv
    for v in range(nv):
        if parent[v] != -1:
            is_leaf[parent[v]] = False
    D = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            best, leaf_hit = -1, False
            for v in range(nv):
                if i in node_sets[v] and j in node_sets[v] and depth[v] >= best:
                    best, leaf_hit = depth[v], is_leaf[v]
            if best >= 0:
                if not leaf_hit:
                    D[i, j] = D[j, i] = q ** (-best)
                elif ell > 0:
                    D[i, j] = D[j, i] = q ** (-(best + ell))
    return D


def _random_laminar(m, q, seed, depth=3):
    """Случайное ламинарное семейство (дерево разбиений) + parent."""
    rng = np.random.default_rng(seed)
    node_sets = [set(range(m))]
    parent = [-1]
    frontier = [0]
    for _ in range(depth):
        new = []
        for v in frontier:
            S = sorted(node_sets[v])
            if len(S) < 2:
                continue
            k = min(q, len(S))
            lab = rng.integers(0, k, size=len(S))
            groups = [set(S[t] for t in range(len(S)) if lab[t] == c) for c in range(k)]
            for g in [g for g in groups if g]:
                node_sets.append(g)
                parent.append(v)
                new.append(len(node_sets) - 1)
        frontier = new
    return node_sets, parent


def test_per_leaf_ell_reduces_cost_and_mdl_penalizes():
    """Пер-листовой 'мягкий остаток' (тип III) снижает стоимость; MDL-штраф его отключает."""
    m = 4
    D = np.array([[0.0, 0.5, 1.0, 1.0],
                  [0.5, 0.0, 1.0, 1.0],
                  [1.0, 1.0, 0.0, 0.5],
                  [1.0, 1.0, 0.5, 0.0]])
    _, hard = grow_tree(m, D, q=2, lam=0.0, max_nodes=3, seed=0)
    _, soft = grow_tree(m, D, q=2, lam=0.0, max_nodes=3, seed=0, leaf_ell=None)
    assert soft["n_ell"] >= 1 and soft["leaf_ell"] > 0.0
    assert soft["cost_history"][-1] < hard["cost_history"][-1]
    _, penal = grow_tree(m, D, q=2, lam=0.0, max_nodes=3, seed=0,
                         leaf_ell=None, lam_ell=1e6)
    assert penal["n_ell"] == 0                       # штраф делает остатки невыгодными
    assert penal["cost_history"][-1] >= soft["cost_history"][-1]


def test_dp_from_nodes_matches_naive_reference():
    """Векторизованная `_dp_from_nodes` численно совпадает с наивной (в т.ч. при leaf_ell>0)."""
    from src.padic_growth import _dp_from_nodes

    for seed in range(5):
        node_sets, parent = _random_laminar(m=9, q=3, seed=seed)
        for ell in (0.0, 0.1, 0.5):
            fast = _dp_from_nodes(node_sets, parent, 9, 3, ell)
            slow = _naive_dp(node_sets, parent, 9, 3, ell)
            assert np.allclose(fast, slow)
            assert np.allclose(np.diag(fast), 0.0)
            assert np.allclose(fast, fast.T)


def test_growth_recovers_ultrametric_structure():
    t = build_padic_tree(_btree(2, 3), synthetic_root=False)      # бинарное, 8 листьев
    leaves = [i for i, c in enumerate(t.children) if not c]
    m = len(leaves)
    Dstar = np.array([[t.d_p(leaves[a], leaves[b]) for b in range(m)] for a in range(m)])
    tree, info = grow_tree(m, Dstar, q=2, lam=0.0, max_nodes=30, seed=0)
    assert info["cost_history"][-1] < info["cost_history"][0]     # стоимость упала
    assert len(info["gains"]) >= 3                                # дерево реально росло
    # метрика выращенного дерева совпадает с целевой (структура восстановлена)
    Dg = np.array([[tree.d_p(info["item_leaf"][a], info["item_leaf"][b]) for b in range(m)]
                   for a in range(m)])
    iu = np.triu_indices(m, 1)
    assert spearman(Dg[iu], Dstar[iu]) >= 0.9
    assert growth_cost(tree, info["item_leaf"], Dstar, lam=0.0) == pytest.approx(
        info["cost_history"][-1])


def test_mdl_penalty_limits_growth():
    t = build_padic_tree(_btree(2, 3), synthetic_root=False)
    leaves = [i for i, c in enumerate(t.children) if not c]
    m = len(leaves)
    Dstar = np.array([[t.d_p(leaves[a], leaves[b]) for b in range(m)] for a in range(m)])
    n_free = grow_tree(m, Dstar, q=2, lam=0.0, max_nodes=40, seed=0)[1]["n_nodes"]
    n_mdl = grow_tree(m, Dstar, q=2, lam=0.5, max_nodes=40, seed=0)[1]["n_nodes"]
    assert n_mdl <= n_free                                        # MDL останавливает рост раньше


def test_growth_holdout_confirms_structure():
    """Hold-out (val_frac) не ломает восстановление на чистой цели и даёт валидные кривые."""
    t = build_padic_tree(_btree(2, 3), synthetic_root=False)
    leaves = [i for i, c in enumerate(t.children) if not c]
    m = len(leaves)
    Dstar = np.array([[t.d_p(leaves[a], leaves[b]) for b in range(m)] for a in range(m)])
    tree, info = grow_tree(m, Dstar, q=2, lam=0.0, max_nodes=30, seed=0, val_frac=0.4)
    assert len(info["cost_history_val"]) == len(info["cost_history"])
    val = info["cost_history_val"]
    assert all(val[i + 1] <= val[i] + 1e-12 for i in range(len(val) - 1))   # val не растёт
    iu = np.triu_indices(m, 1)
    Dg = np.array([[tree.d_p(info["item_leaf"][a], info["item_leaf"][b]) for b in range(m)]
                   for a in range(m)])
    assert spearman(Dg[iu], Dstar[iu]) >= 0.9


def test_holdout_stops_earlier_on_noise():
    """На зашумлённой (неультраметрической) цели hold-out останавливает рост не позже, чем без него."""
    rng = np.random.default_rng(0)
    m = 8
    N = rng.random((m, m))
    Dnoise = (N + N.T) / 2.0
    np.fill_diagonal(Dnoise, 0.0)
    n_free = grow_tree(m, Dnoise, q=2, lam=0.0, max_nodes=4 * m, seed=0)[1]["n_nodes"]
    _, info = grow_tree(m, Dnoise, q=2, lam=0.0, max_nodes=4 * m, seed=0, val_frac=0.5)
    assert info["n_nodes"] <= n_free                              # hold-out не даёт расти лишнего
    val = info["cost_history_val"]
    assert all(val[i + 1] <= val[i] + 1e-12 for i in range(len(val) - 1))
