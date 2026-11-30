# ==============================================================================
# ФАЙЛ: test_berkovich_encoder.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Тесты энкодера Берковича: capability, онтология-цель, grad-check, обучение."""

import numpy as np
import pytest

from src.berkovich_encoder import (
    BerkovichEncoder,
    build_routes,
    build_routes_visible,
    merge_berkovich_encoders,
    split_berkovich_encoder,
    tree_targets,
)
from src.ontology_io import Ontology
from src.padic_object import build_padic_tree
from src.stage4_eval import (
    link_prediction,
    mrr,
    nodes_by_depth,
    parent_level_candidates,
)

EDGES_ONT = {
    "a": (), "b": ("a",), "c": ("a",), "d": ("b",), "e": ("b",), "f": ("c",),
}


def _onto():
    return Ontology(
        name="t", node_ids=tuple("abcdef"),
        labels={k: (k,) for k in "abcdef"}, parents=EDGES_ONT,
    )


def _all_pairs(n):
    iu = np.triu_indices(n, 1)
    return np.stack([iu[0], iu[1]], axis=1)


def test_capability_from_true_addresses_is_exact():
    t = build_padic_tree(_onto())
    enc = BerkovichEncoder(t.n_nodes, dim=t.max_depth, q=t.q, seed=0)
    enc.init_from_addresses([t.address(i) for i in range(t.n_nodes)],
                            [t.depth(i) for i in range(t.n_nodes)])
    for i in range(t.n_nodes):
        for j in range(t.n_nodes):
            expected = t.depth(i) + t.depth(j) - 2 * t.lca_depth(i, j)
            assert enc.hard_distance(i, j) == pytest.approx(float(expected))


def test_capability_perfect_mrr_on_tree():
    t = build_padic_tree(_onto())
    enc = BerkovichEncoder(t.n_nodes, dim=t.max_depth, q=t.q, seed=0)
    enc.init_from_addresses([t.address(i) for i in range(t.n_nodes)],
                            [t.depth(i) for i in range(t.n_nodes)])
    n = t.n_nodes
    depth, by_depth = nodes_by_depth(n, t.edges())
    cand_of = lambda c: parent_level_candidates(c, depth, by_depth)   # noqa: E731
    held = [(i, int(p)) for i, p in t.edges() if p != 0]
    ranks = link_prediction(enc.dist_fn(), held, cand_of)
    assert mrr(ranks) == pytest.approx(1.0)


def test_soft_loss_near_zero_at_truth():
    t = build_padic_tree(_onto())
    enc = BerkovichEncoder(t.n_nodes, dim=t.max_depth, q=t.q, beta=8.0, tau=0.05, seed=0)
    enc.init_from_addresses([t.address(i) for i in range(t.n_nodes)],
                            [t.depth(i) for i in range(t.n_nodes)])
    pairs = _all_pairs(t.n_nodes)
    targets = tree_targets(t, pairs)
    loss, _, _ = enc._loss_and_grad(pairs[:, 0], pairs[:, 1], targets)
    assert loss < 0.02


def test_fit_reduces_loss():
    t = build_padic_tree(_onto())
    enc = BerkovichEncoder(t.n_nodes, dim=t.max_depth, q=t.q, seed=0)
    pairs = _all_pairs(t.n_nodes)
    targets = tree_targets(t, pairs)
    enc.fit(pairs, targets, epochs=150, lr=0.1, batch=64, seed=0)
    assert enc.loss_history_[-1] < enc.loss_history_[0]
    assert np.all(np.isfinite(enc.theta)) and np.all(enc.level >= 0.0)


def test_build_routes_visible_uses_only_visible_edges():
    # цепочка без ветвлений -> нет маршрутных запросов
    assert build_routes_visible(5, [-1, 0, 1, 2, -1])["anchor"].shape[0] == 0
    # 0->{1,2}, 1->3, узел 4 изолирован: запросы только у 1,2 (на корне) и 3
    r = build_routes_visible(5, [-1, 0, 0, 1, -1])
    assert set(r["anchor"].tolist()) == {1, 2, 3}
    assert r["cand"].tolist()[:2] == [1, 2]        # кандидаты корня
    assert r["cand_ptr"][-1] == r["cand"].shape[0]


def test_encoder_grad_matches_finite_difference():
    enc = BerkovichEncoder(n_nodes=5, dim=4, q=3, beta=3.0, tau=0.5, seed=0)
    enc.level = np.array([1.0, 2.0, 1.5, 0.5, 3.0])
    U = np.array([0, 1, 2, 3]); V = np.array([4, 4, 0, 1]); T = np.array([2.0, 3.0, 1.0, 4.0])
    _, gtheta, glevel = enc._loss_and_grad(U, V, T)

    def loss_of(theta, level):
        e = BerkovichEncoder(5, 4, 3, beta=3.0, tau=0.5)
        e.theta = theta
        e.level = level
        return e._loss_and_grad(U, V, T)[0]

    eps = 1e-6
    for i, k in [(0, 0), (1, 2), (3, 1)]:
        tp = enc.theta.copy(); tp[i, k] += eps
        tm = enc.theta.copy(); tm[i, k] -= eps
        numeric = (loss_of(tp, enc.level) - loss_of(tm, enc.level)) / (2 * eps)
        assert numeric == pytest.approx(gtheta[i, k], abs=1e-4)
    for i in range(5):
        lp = enc.level.copy(); lp[i] += eps
        lm = enc.level.copy(); lm[i] -= eps
        numeric = (loss_of(enc.theta, lp) - loss_of(enc.theta, lm)) / (2 * eps)
        assert numeric == pytest.approx(glevel[i], abs=1e-4)


# ---- параллельное обучение: точное слияние/разделение (I12/I13) ----

def test_merge_split_roundtrip_and_within_group_exact():
    e1 = BerkovichEncoder(5, dim=3, q=2, seed=0)
    e1.level = np.array([0.4, 1.2, 2.6, 0.1, 3.0])
    e2 = BerkovichEncoder(4, dim=3, q=2, seed=1)
    e2.level = np.array([1.1, 0.7, 2.2, 1.9])
    merged, sizes = merge_berkovich_encoders([e1, e2])
    assert merged.n_nodes == 9 and merged.dim == 4 and merged.q == 2
    off2 = sizes[0]
    # внутри группы d_B сохраняется точно
    for i in range(e1.n_nodes):
        for j in range(i + 1, e1.n_nodes):
            assert merged.hard_distance(i, j) == pytest.approx(e1.hard_distance(i, j), abs=1e-9)
    # между группами d_B = ℓ_u + ℓ_v + 2 (первый разряд отличается)
    for i in range(e1.n_nodes):
        for j in range(e2.n_nodes):
            assert merged.hard_distance(i, off2 + j) == pytest.approx(
                e1.level[i] + e2.level[j] + 2.0, abs=1e-9)
    # merge -> split: точный round-trip
    back = split_berkovich_encoder(merged, sizes)
    assert np.allclose(back[0].theta, e1.theta) and np.allclose(back[0].level, e1.level)
    assert np.allclose(back[1].theta, e2.theta) and np.allclose(back[1].level, e2.level)
    assert back[0].dim == 3 and back[0].q == 2 and back[0].n_nodes == 5


def test_merge_split_berkovich_validation():
    with pytest.raises(ValueError):
        merge_berkovich_encoders([BerkovichEncoder(2, 2, q=2), BerkovichEncoder(2, 2, q=3)])
    with pytest.raises(ValueError):
        merge_berkovich_encoders([BerkovichEncoder(2, 2, q=2), BerkovichEncoder(2, 3, q=2)])
    merged, _ = merge_berkovich_encoders([BerkovichEncoder(2, 2, q=2),
                                          BerkovichEncoder(3, 2, q=2)])
    with pytest.raises(ValueError):
        split_berkovich_encoder(merged, [1, 1])


# ---- prefix/routing-CE (L1-контракт) ----

def test_route_loss_grad_matches_finite_difference():
    t = build_padic_tree(_onto())
    routes = build_routes(t)
    dim = max(2, t.max_depth)
    enc = BerkovichEncoder(t.n_nodes, dim=dim, q=t.q, beta=3.0, tau=0.5, seed=0)
    enc.level = np.linspace(0.5, 2.5, t.n_nodes)
    loss, gtheta, glevel = enc._route_loss_and_grad(routes)
    assert loss > 0.0

    def L(theta, level):
        e = BerkovichEncoder(t.n_nodes, dim=dim, q=t.q, beta=3.0, tau=0.5)
        e.theta = theta
        e.level = level
        return e._route_loss_and_grad(routes)[0]

    eps = 1e-6
    for i, k in [(0, 0), (2, 1), (4, 0)]:
        tp = enc.theta.copy(); tp[i, k] += eps
        tm = enc.theta.copy(); tm[i, k] -= eps
        numeric = (L(tp, enc.level) - L(tm, enc.level)) / (2 * eps)
        assert numeric == pytest.approx(gtheta[i, k], abs=1e-4)
    for i in range(t.n_nodes):
        lp = enc.level.copy(); lp[i] += eps
        lm = enc.level.copy(); lm[i] -= eps
        numeric = (L(enc.theta, lp) - L(enc.theta, lm)) / (2 * eps)
        assert numeric == pytest.approx(glevel[i], abs=1e-4)


def test_fit_with_routes_reduces_route_loss():
    t = build_padic_tree(_onto())
    routes = build_routes(t)
    enc = BerkovichEncoder(t.n_nodes, dim=max(2, t.max_depth), q=t.q, seed=0)
    pairs = _all_pairs(t.n_nodes)
    targets = tree_targets(t, pairs)
    l0 = enc._route_loss_and_grad(routes)[0]
    enc.fit(pairs, targets, epochs=120, lr=0.1, batch=64, seed=0,
            routes=routes, route_weight=1.0)
    l1 = enc._route_loss_and_grad(routes)[0]
    assert l1 < l0
    assert np.all(np.isfinite(enc.theta)) and np.all(enc.level >= 0.0)
