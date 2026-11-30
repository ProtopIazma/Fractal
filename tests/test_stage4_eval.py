# ==============================================================================
# ФАЙЛ: test_stage4_eval.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Smoke-тесты харнесса оценки Stage 4 (K3): link-prediction + Spearman."""

import numpy as np
import pytest

from src.stage4_eval import (
    bootstrap_ci,
    depths,
    euclid_dist_fn,
    graph_dist_matrix,
    hits_at_k,
    link_prediction,
    mrr,
    nodes_by_depth,
    parent_level_candidates,
    rank_of_true,
    sample_pairs,
    spearman,
    spearman_dp_graph,
)

# дерево: 0 (корень) -> 1, 2 ; 1 -> 3, 4
N = 5
EDGES = [(1, 0), (2, 0), (3, 1), (4, 1)]


def _graph_dist_fn():
    D = graph_dist_matrix(N, EDGES)
    return lambda i, j: float(D[int(i), int(j)])


def test_depths_and_levels():
    depth, parent = depths(N, EDGES)
    assert depth == [0, 1, 1, 2, 2]
    assert parent == [-1, 0, 0, 1, 1]
    d, by_depth = nodes_by_depth(N, EDGES)
    assert by_depth == {0: [0], 1: [1, 2], 2: [3, 4]}


def test_graph_dist_matrix():
    D = graph_dist_matrix(N, EDGES)
    assert np.allclose(np.diag(D), 0.0)
    assert D[3, 1] == pytest.approx(1.0)      # родитель
    assert D[1, 2] == pytest.approx(2.0)      # сиблинги через корень
    assert D[3, 4] == pytest.approx(2.0)      # сиблинги через узел 1
    assert np.allclose(D, D.T)


def test_parent_level_candidates_excludes_siblings():
    depth, by_depth = nodes_by_depth(N, EDGES)
    cand = parent_level_candidates(3, depth, by_depth)
    assert cand == [1, 2]                       # уровень depth-1 = 1; сиблинг 4 исключён


def test_rank_of_true_and_link_prediction():
    depth, by_depth = nodes_by_depth(N, EDGES)
    dist = _graph_dist_fn()
    cand_of = lambda c: parent_level_candidates(c, depth, by_depth)   # noqa: E731
    # истинный родитель ближе остальных -> ранг 1
    assert rank_of_true(dist, 3, 1, cand_of(3)) == 1
    held = [(3, 1), (4, 1), (1, 0), (2, 0)]
    ranks = link_prediction(dist, held, cand_of)
    assert list(ranks) == [1, 1, 1, 1]
    assert mrr(ranks) == pytest.approx(1.0)
    assert hits_at_k(ranks, 1) == pytest.approx(1.0)


def test_random_distance_gives_partial_mrr():
    depth, by_depth = nodes_by_depth(N, EDGES)
    rng = np.random.default_rng(0)
    M = rng.random((N, N))
    M = (M + M.T) / 2
    np.fill_diagonal(M, 0.0)
    dist = lambda i, j: float(M[int(i), int(j)])       # noqa: E731
    cand_of = lambda c: parent_level_candidates(c, depth, by_depth)   # noqa: E731
    ranks = link_prediction(dist, [(3, 1), (4, 1)], cand_of)
    assert all(1 <= r <= 3 for r in ranks)
    assert 0.0 < mrr(ranks) <= 1.0


def test_spearman_dp_graph_monotone():
    dist = _graph_dist_fn()
    D = graph_dist_matrix(N, EDGES)
    rho = spearman_dp_graph(dist, N, D, m=400, seed=0)
    assert rho > 0.8                            # граф-дистанция монотонна сама с собой


def test_sample_pairs_and_euclid_adapter():
    a, b = sample_pairs(10, 50, seed=1)
    assert len(a) == len(b)
    assert np.all(a != b)
    emb = np.array([[0.0, 0.0], [3.0, 4.0], [3.0, 0.0]])
    dfn = euclid_dist_fn(emb)
    assert dfn(0, 1) == pytest.approx(5.0)
    assert dfn(1, 2) == pytest.approx(4.0)


# ---- статистика (перенесена из semantic_eval) ----

def test_spearman_monotonic():
    x = np.arange(20.0)
    assert spearman(x, x) == pytest.approx(1.0)
    assert spearman(x, -x) == pytest.approx(-1.0)


def test_bootstrap_ci_contains_mean():
    rng = np.random.default_rng(0)
    values = rng.normal(5.0, 1.0, size=500)
    lo, hi = bootstrap_ci(values, np.mean, n_boot=500, seed=0)
    assert lo < 5.0 < hi
    assert hi > lo


def test_spearman_dist_graph_alias():
    """K2 названа честно (dist, а не dp); старое имя сохранено как alias."""
    import src.stage4_eval as ev

    assert ev.spearman_dp_graph is ev.spearman_dist_graph


def test_k3_v2_criterion_document_exists():
    """«Frozen» проверяем: документ критерия лежит в репозитории (не в results/)."""
    import os

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.isfile(os.path.join(root, "docs", "K3_V2_CRITERION.md"))
