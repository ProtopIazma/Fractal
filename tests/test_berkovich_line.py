# ==============================================================================
# ФАЙЛ: test_berkovich_line.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Тесты линии Берковича: типы I/II/III, путевая метрика, согласие с деревом, soft-градиент."""

import numpy as np
import pytest

from src.berkovich_line import (
    BerkovichPoint,
    _k_soft_and_dk,
    berkovich_metric,
    berkovich_ultrametric,
    center_diff_level,
    join_level,
    soft_berkovich_metric,
    soft_first_diff_level,
)
from src.ontology_io import Ontology
from src.padic_object import build_padic_tree


def _onto():
    return Ontology(
        name="t", node_ids=("a", "b", "c", "d", "e"),
        labels={k: (k,) for k in "abcde"},
        parents={"a": (), "b": ("a",), "c": ("a",), "d": ("b",), "e": ("b",)},
    )


def test_center_diff_level_variable_length():
    assert center_diff_level((0, 1, 2), (0, 1, 3)) == 2
    assert center_diff_level((0, 1), (0, 1)) == 2
    assert center_diff_level((0,), (0, 1, 2)) == 1        # предок
    assert center_diff_level((1,), (0, 1)) == 0


def test_point_types_and_radius():
    assert BerkovichPoint((0,), 2.0, q=2).point_type == "II"
    assert BerkovichPoint((0,), 2.5, q=2).point_type == "III"
    assert BerkovichPoint((0,), float("inf"), q=2).point_type == "I"
    assert BerkovichPoint((0,), 3.0, q=2).radius == pytest.approx(2 ** -3)
    assert BerkovichPoint((0,), float("inf"), q=2).radius == 0.0
    with pytest.raises(ValueError):
        BerkovichPoint((5,), 1.0, q=5)                    # цифра вне [0, q)
    with pytest.raises(ValueError):
        BerkovichPoint((0,), -1.0, q=2)


def test_metric_nested_and_disjoint():
    root = BerkovichPoint((0,), 0.0, q=2)
    deep = BerkovichPoint((0, 0, 0, 0), 4.0, q=2)         # вложены (префикс)
    assert berkovich_metric(root, deep) == pytest.approx(4.0)
    other = BerkovichPoint((1,), 1.0, q=2)                # различие на 1-м разряде
    assert join_level(root, other) == 0.0
    assert berkovich_metric(root, other) == pytest.approx(1.0)
    assert berkovich_metric(root, root) == 0.0


def test_metric_matches_tree_graph_distance_and_ultrametric():
    t = build_padic_tree(_onto())
    pts = [BerkovichPoint(t.address(i), float(t.depth(i)), q=t.q) for i in range(t.n_nodes)]
    for i in range(t.n_nodes):
        for j in range(t.n_nodes):
            expected = t.depth(i) + t.depth(j) - 2 * t.lca_depth(i, j)
            assert berkovich_metric(pts[i], pts[j]) == pytest.approx(float(expected))
            if i != j:
                assert berkovich_ultrametric(pts[i], pts[j]) == pytest.approx(t.d_p(i, j))
            else:
                assert berkovich_ultrametric(pts[i], pts[j]) == 0.0


def test_soft_first_diff_level_matches_hard():
    beta = 8.0
    a = np.array([0.0, 0.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0, 0.0])
    c = np.array([0.0, 0.0, 1.0, 0.0])
    assert float(soft_first_diff_level(a, a, beta)) == pytest.approx(4.0, abs=1e-4)
    assert float(soft_first_diff_level(a, b, beta)) == pytest.approx(1.0, abs=5e-3)
    assert float(soft_first_diff_level(a, c, beta)) == pytest.approx(2.0, abs=5e-3)


def test_soft_first_diff_level_grad_finite_difference():
    beta = 3.0
    rng = np.random.default_rng(0)
    delta = rng.normal(size=(5, 4))
    _, dk = _k_soft_and_dk(delta, beta)
    eps = 1e-6
    for m in range(4):
        step = np.zeros_like(delta)
        step[:, m] = eps
        kp, _ = _k_soft_and_dk(delta + step, beta)
        km, _ = _k_soft_and_dk(delta - step, beta)
        assert np.allclose((kp - km) / (2 * eps), dk[:, m], atol=1e-4)


def test_soft_berkovich_metric_shape_and_weights():
    d, w = soft_berkovich_metric(
        np.array([0.0, 3.0]), np.array([2.0, 3.0]), np.array([1.0, 4.0]), tau=0.25)
    assert d.shape == (2,)
    assert w.shape == (2, 3)
    assert np.allclose(w.sum(axis=-1), 1.0)
    # первая пара: min(0,2,1)=0 -> d ~ 2 (soft-min близко к жёсткому)
    assert d[0] == pytest.approx(2.0, abs=0.05)
