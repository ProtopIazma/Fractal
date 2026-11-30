# ==============================================================================
# ФАЙЛ: baselines.py
# НАЗНАЧЕНИЕ: Baselines: random / one-hot+Euclid / co-occurrence+PCA / Poincaré.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Baselines для Stage 4 (numpy/scipy/stdlib; без torch/nltk/networkx).

  * ``random_embedding`` / ``onehot_embedding`` / ``cooccurrence_embedding`` — простые
    ориентиры;
  * ``PoincareEmbedding`` — гиперболические эмбеддинги (Nickel & Kiela 2017) через
    Riemannian SGD на numpy — главный конкурент.

Все функции принимают граф is-a как список рёбер ``(child_idx, parent_idx)`` (int),
чтобы быть независимыми от ``Ontology`` (маппинг id -> индекс делает harness).
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np

__all__ = [
    "poincare_distance",
    "PoincareEmbedding",
    "random_embedding",
    "onehot_embedding",
    "cooccurrence_embedding",
    "euclidean_distance_matrix",
    "mean_pair_distance",
]


def poincare_distance(u: np.ndarray, v: np.ndarray, eps: float = 1e-9) -> float:
    """Расстояние в единичном шаре Пуанкаре (кривизна −1)."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    nu = min(float(np.dot(u, u)), 1.0 - eps)
    nv = min(float(np.dot(v, v)), 1.0 - eps)
    sq = float(np.dot(u - v, u - v))
    arg = 1.0 + 2.0 * sq / ((1.0 - nu) * (1.0 - nv))
    return float(np.arccosh(max(arg, 1.0)))


def _exp0(g: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    n = float(np.linalg.norm(g))
    if n < eps:
        return np.array(g, dtype=float)
    return np.tanh(n / 2.0) * g / n


def _proj(u: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    lim = 1.0 - eps
    n = float(np.linalg.norm(u))
    return u * (lim / n) if n >= lim else u


def _riemann_grad_d(u: np.ndarray, v: np.ndarray,
                    eps: float = 1e-9) -> Tuple[np.ndarray, np.ndarray]:
    """Римановы градиенты ``d(u,v)`` по ``u`` и ``v`` (Poincaré ball)."""
    nu = min(float(np.dot(u, u)), 1.0 - eps)
    nv = min(float(np.dot(v, v)), 1.0 - eps)
    a, b = 1.0 - nu, 1.0 - nv
    diff = u - v
    sq = float(np.dot(diff, diff))
    gamma = 1.0 + 2.0 * sq / (a * b)
    denom = np.sqrt(max(gamma * gamma - 1.0, 1e-30))
    gu = ((a / b) * diff + (sq / b) * u) / denom
    gv = (-(b / a) * diff + (sq / a) * v) / denom
    return gu, gv


class PoincareEmbedding:
    """Poincaré-эмбеддинги, обучение Riemannian SGD с негативами (numpy)."""

    def __init__(self, n_nodes: int, dim: int = 2, seed: int = 0, eps: float = 1e-9):
        self.n_nodes = int(n_nodes)
        self.dim = int(dim)
        self.eps = float(eps)
        rng = np.random.default_rng(seed)
        raw = rng.normal(size=(self.n_nodes, self.dim)) * 0.01
        self.emb = np.array([_exp0(x, self.eps) for x in raw])
        self.loss_history_: List[float] = []

    def distance(self, i: int, j: int) -> float:
        return poincare_distance(self.emb[i], self.emb[j], self.eps)

    def distance_matrix(self) -> np.ndarray:
        n = self.n_nodes
        m = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                m[i, j] = m[j, i] = self.distance(i, j)
        return m

    def fit(self, edges, negatives: int = 5, epochs: int = 200,
            lr: float = 0.1, seed: int = 0) -> "PoincareEmbedding":
        edges = np.asarray(list(edges), dtype=int).reshape(-1, 2) if edges else np.zeros((0, 2), int)
        if edges.shape[0] == 0:
            return self
        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            total, count = 0.0, 0
            for e in rng.permutation(edges.shape[0]):
                u, v = int(edges[e, 0]), int(edges[e, 1])
                if u == v:
                    continue
                cand = [v] + [int(rng.integers(0, self.n_nodes)) for _ in range(negatives)]
                ds = np.array([poincare_distance(self.emb[u], self.emb[c], self.eps)
                               for c in cand])
                m = float(ds.min())
                lse = -m + float(np.log(np.exp(-(ds - m)).sum()))
                total += float(ds[0]) + lse
                count += 1
                coef = -np.exp(-ds - lse)
                coef[0] += 1.0
                gu = np.zeros(self.dim)
                grads: Dict[int, np.ndarray] = {c: np.zeros(self.dim) for c in cand}
                for k, c in enumerate(cand):
                    gu_k, gv_k = _riemann_grad_d(self.emb[u], self.emb[c], self.eps)
                    gu += coef[k] * gu_k
                    grads[c] += coef[k] * gv_k
                self.emb[u] = _proj(self.emb[u] - lr * gu, self.eps)
                for c in cand:
                    self.emb[c] = _proj(self.emb[c] - lr * grads[c], self.eps)
            self.loss_history_.append(total / max(count, 1))
        return self


def random_embedding(n_nodes: int, dim: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(int(n_nodes), int(dim)))


def onehot_embedding(n_nodes: int) -> np.ndarray:
    return np.eye(int(n_nodes))


def cooccurrence_embedding(n_nodes: int, edges, dim: int = 8, seed: int = 0) -> np.ndarray:
    """Co-occurrence (2-шаговая смежность) + PCA (sklearn)."""
    from sklearn.decomposition import PCA

    n = int(n_nodes)
    adj = np.zeros((n, n))
    for c, p in edges:
        adj[int(c), int(p)] = adj[int(p), int(c)] = 1.0
    cooc = adj @ adj
    k = max(1, min(int(dim), n - 1)) if n > 1 else 1
    return PCA(n_components=k, random_state=seed).fit_transform(cooc)


def euclidean_distance_matrix(emb) -> np.ndarray:
    v = np.asarray(emb, dtype=float).reshape(len(emb), -1)
    sq = (v ** 2).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (v @ v.T)
    return np.sqrt(np.clip(d2, 0.0, None))


def mean_pair_distance(matrix) -> float:
    m = np.asarray(matrix, dtype=float)
    n = m.shape[0]
    if n < 2:
        return 0.0
    iu = np.triu_indices(n, 1)
    return float(m[iu].mean())
