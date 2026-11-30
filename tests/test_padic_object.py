# ==============================================================================
# ФАЙЛ: test_padic_object.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Smoke-тесты p-адического объекта (Stage 4): геометрия, адрес, d_p, рост, слияние."""

import pytest

from src.ontology_io import Ontology
from src.padic_object import build_padic_tree, merge_trees
from src.stage4_eval import (
    graph_dist_matrix,
    link_prediction,
    mrr,
    nodes_by_depth,
    parent_level_candidates,
    spearman_dp_graph,
)


def _onto1():
    return Ontology(
        name="t1",
        node_ids=("a", "b", "c", "d", "e"),
        labels={"a": ("a",), "b": ("b",), "c": ("c",), "d": ("d",), "e": ("e",)},
        parents={"a": (), "b": ("a",), "c": ("a",), "d": ("b",), "e": ("b",)},
    )


def test_build_structure_and_invariants():
    t = build_padic_tree(_onto1())
    assert t.q == 2                                  # max_arity
    assert t.n_nodes == 6                            # синтетический корень + 5
    assert sum(1 for p in t.parent if p == -1) == 1  # I5 один корень
    assert t.max_arity <= t.q                        # I2
    assert t.depth(0) == 0
    assert [t.ids[i] for i in t.children[1]] == ["b", "c"]
    assert t.parent[0] == -1


def test_address_prefix_and_dp():
    t = build_padic_tree(_onto1())
    ix = t.index()
    assert t.address(ix["a"]) == (0,)
    assert t.address(ix["b"]) == (0, 0)
    assert t.address(ix["c"]) == (0, 1)
    assert t.address(ix["d"]) == (0, 0, 0)
    assert t.d_p(ix["b"], ix["b"]) == 0.0
    assert t.d_p(ix["a"], ix["b"]) == pytest.approx(2 ** -1)      # LCA 'a' (1)
    assert t.d_p(ix["b"], ix["c"]) == pytest.approx(2 ** -1)      # LCA 'a' (1)
    assert t.d_p(ix["b"], ix["d"]) == pytest.approx(2 ** -2)      # LCA 'b' (2)
    assert t.d_p(ix["d"], ix["e"]) == pytest.approx(2 ** -2)      # сиблинги (LCA 'b')
    assert t.is_ancestor(ix["a"], ix["d"]) and t.is_ancestor(ix["b"], ix["e"])
    assert not t.is_ancestor(ix["c"], ix["d"])


def test_harness_link_prediction_is_perfect_on_tree():
    t = build_padic_tree(_onto1())
    n = t.n_nodes
    edges = t.edges()
    depth, by_depth = nodes_by_depth(n, edges)
    cand_of = lambda c: parent_level_candidates(c, depth, by_depth)   # noqa: E731
    held = [(i, int(p)) for i, p in edges if p != 0]                  # все, кроме уровня корня
    ranks = link_prediction(t.to_dist_fn(), held, cand_of)
    assert len(ranks) == len(held)
    assert mrr(ranks) == pytest.approx(1.0)


def test_spearman_dp_graph_positive():
    t = build_padic_tree(_onto1())
    D = graph_dist_matrix(t.n_nodes, t.edges())
    rho = spearman_dp_graph(t.to_dist_fn(), t.n_nodes, D, m=200, seed=0)
    assert rho > 0.2                              # положительная связь (d_p и путевая метрика)


def test_subtree_extracts_and_preserves_notation():
    """PadicTree.subtree(v): корень -> v, состав и относительные LCA сохранены."""
    t = build_padic_tree(_onto1())
    ix = t.index()
    st = t.subtree(ix["b"])
    assert st.ids[0] == "b" and st.parent[0] == -1
    assert set(st.ids) == {"b", "d", "e"} and st.q == t.q
    dv = t.depth(ix["b"])
    for i in range(st.n_nodes):
        for j in range(st.n_nodes):
            a, b = t.ids.index(st.ids[i]), t.ids.index(st.ids[j])
            assert st.lca_depth(i, j) == t.lca_depth(a, b) - dv
    with pytest.raises(ValueError):
        t.subtree(t.n_nodes)


def test_add_child_growth_and_limit():
    t = build_padic_tree(_onto1())
    ix = t.index()
    t2 = t.add_child(ix["c"], "c1", child_label=("c1",))
    assert t2.n_nodes == t.n_nodes + 1
    assert t2.depth(t2.index()["c1"]) == t.depth(ix["c"]) + 1
    assert t2.is_ancestor(ix["c"], t2.index()["c1"])
    # узел 'a' уже имеет q=2 детей (b, c) -> рост запрещён
    with pytest.raises(ValueError):
        t.add_child(ix["a"], "a9")


def test_merge_trees_is_exact_and_separates():
    t1 = build_padic_tree(_onto1())
    onto2 = Ontology(name="t2", node_ids=("x", "y"),
                     labels={"x": ("x",), "y": ("y",)},
                     parents={"x": (), "y": ("x",)})
    t2 = build_padic_tree(onto2)
    merged = merge_trees([t1, t2])
    assert merged.n_nodes == 1 + t1.n_nodes + t2.n_nodes
    assert len(merged.children[0]) == 2               # корни двух деревьев под новым корнем
    ix = merged.index()
    # узлы из разных деревьев: LCA = новый корень (depth 0) -> d_p = q^0 = 1
    assert merged.d_p(ix["d"], ix["y"]) == pytest.approx(1.0)
    # внутри t1 структура сохранена; слияние добавило уровень корня (все глубины +1)
    assert merged.is_ancestor(ix["b"], ix["d"])
    assert merged.d_p(ix["b"], ix["d"]) == pytest.approx(merged.q ** -3)


def test_build_q_too_small_raises():
    with pytest.raises(ValueError):
        build_padic_tree(_onto1(), q=1)               # узел 'a' имеет 2 ребёнка > q=1
