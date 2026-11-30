# ==============================================================================
# ФАЙЛ: padic_recursive.py
# НАЗНАЧЕНИЕ: Рекурсивный энкодер «листья + общее ядро» (вариант 1).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — рекурсивный энкодер «листья + общее ядро» (вариант 1, продолжение).

Параметры: ``θ`` только у **листьев** + **одно** общее ядро ``W, b`` (``D×D``+``D``),
общее на всех уровнях. Координаты внутренних узлов **выводятся** снизу-вверх:
    coord(v) = W @ mean_{c∈children(v)} coord(c) + b.
Обучение — contrastive по мягкой ``d_p`` (как в ``PadicEncoder``), но градиент идёт
**обратным проходом по дереву**: ``∂loss/∂coord(c) += (Wᵀ/k)·∂loss/∂coord(v)`` (``k`` = арность),
``∂loss/∂W += outer(∂loss/∂coord(v), mean children)``. Это даёт и ``θ``-листьев, и ``W``.

Параметров: ``n_leaves·D + D² + D`` против ``n·D`` у flat-энкодера. Внутренние узлы, не
виденные при обучении, выводятся ядром (обобщение).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from src.padic_base import require_prime
from src.padic_object import PadicTree

__all__ = ["RecursivePadicEncoder"]


def _soft_and_delta(A: np.ndarray, B: np.ndarray, q: int, beta: float):
    """Мягкая ``d_soft`` и ``∂d/∂(A−B)`` по последней оси (см. ``PadicEncoder``)."""
    delta = A - B
    agree = np.exp(-beta * delta * delta)
    before = np.ones_like(agree)
    if agree.shape[-1] > 1:
        before[..., 1:] = np.cumprod(agree, axis=-1)[..., :-1]
    w = float(q) ** (-np.arange(agree.shape[-1]))
    tail = before * (1.0 - agree) * w
    d = tail.sum(axis=-1)
    rev = np.cumsum(tail[..., ::-1], axis=-1)[..., ::-1]
    suf = rev - tail
    grad = -2.0 * beta * delta * (suf - agree * before * w)
    return d, grad


class RecursivePadicEncoder:
    """Ультраметрический энкодер с общим фрактальным ядром."""

    def __init__(self, tree: PadicTree, dim: int, q: int = 2, beta: float = 4.0, seed: int = 0):
        if dim <= 0:
            raise ValueError("dim должен быть положительным")
        self.tree = tree
        self.dim = int(dim)
        self.q = require_prime(q, name="q")      # база p-адики обязана быть простой
        self.beta = float(beta)
        self.children = tree.children
        self.leaves: List[int] = [i for i in range(tree.n_nodes) if not tree.children[i]]
        self.slot: Dict[int, int] = {node: k for k, node in enumerate(self.leaves)}
        rng = np.random.default_rng(seed)
        self.theta_leaf = rng.normal(scale=0.1, size=(len(self.leaves), self.dim))
        self.W = np.zeros((self.dim, self.dim))
        self.b = np.zeros(self.dim)
        self.loss_history_: List[float] = []

    @property
    def n_params(self) -> int:
        return len(self.leaves) * self.dim + self.dim * self.dim + self.dim

    def _forward(self):
        n, d = self.tree.n_nodes, self.dim
        coords = np.zeros((n, d))
        cmean = np.zeros((n, d))
        for i in range(n - 1, -1, -1):        # дети имеют больший индекс -> снизу вверх
            kids = self.children[i]
            if kids:
                m = coords[list(kids)].mean(axis=0)
                cmean[i] = m
                coords[i] = self.W @ m + self.b
            else:
                coords[i] = self.theta_leaf[self.slot[i]]
        return coords, cmean

    def coords(self) -> np.ndarray:
        return self._forward()[0]

    def digits(self) -> np.ndarray:
        return np.mod(np.rint(self.coords()).astype(np.int64), self.q)

    def hard_distance(self, i: int, j: int) -> float:
        i, j = int(i), int(j)
        if i == j:
            return 0.0
        a, b = self.digits()[i], self.digits()[j]
        diff = np.flatnonzero(a != b)
        return 0.0 if diff.size == 0 else float(self.q ** (-int(diff[0])))

    def dist_fn(self):
        """``dist_fn(i, j)`` для харнесса; цифры предвычисляются один раз (быстро)."""
        digits = self.digits()
        q = self.q

        def f(i, j):
            i, j = int(i), int(j)
            if i == j:
                return 0.0
            diff = np.flatnonzero(digits[i] != digits[j])
            return 0.0 if diff.size == 0 else float(q ** (-int(diff[0])))

        return f

    def fit(self, edges, negatives: int = 5, epochs: int = 200, lr: float = 0.05,
            seed: int = 0, margin: float = 0.5, batch: int = 1024) -> "RecursivePadicEncoder":
        edge_arr = np.asarray(list(edges), dtype=int).reshape(-1, 2)
        if edge_arr.shape[0] == 0:
            return self
        n, d = self.tree.n_nodes, self.dim
        rng = np.random.default_rng(seed)
        m_t = np.zeros_like(self.theta_leaf); v_t = np.zeros_like(self.theta_leaf)
        m_w = np.zeros_like(self.W); v_w = np.zeros_like(self.W)
        m_b = np.zeros_like(self.b); v_b = np.zeros_like(self.b)
        b1, b2, eps = 0.9, 0.999, 1e-8
        step = 0
        self.loss_history_ = []
        for _ in range(epochs):
            perm = rng.permutation(edge_arr.shape[0])
            ep_loss, nb = 0.0, 0
            for s in range(0, edge_arr.shape[0], batch):
                idx = perm[s:s + batch]
                U, V = edge_arr[idx, 0], edge_arr[idx, 1]
                ker = rng.integers(0, n, size=(len(idx), negatives))
                coords, cmean = self._forward()
                dpos, gpos = _soft_and_delta(coords[U], coords[V], self.q, self.beta)
                dneg, gneg = _soft_and_delta(coords[np.repeat(U, negatives)],
                                             coords[ker.reshape(-1)], self.q, self.beta)
                dneg = dneg.reshape(len(idx), negatives)
                gneg = gneg.reshape(-1, d)
                z = dpos[:, None] + margin - dneg
                sigma = 1.0 / (1.0 + np.exp(-z))
                loss = float(np.logaddexp(0.0, z).mean())
                dz = sigma / (len(idx) * negatives)

                gc = np.zeros((n, d))
                cp = dz.sum(axis=1)
                np.add.at(gc, U, cp[:, None] * gpos)
                np.add.at(gc, V, -cp[:, None] * gpos)
                cn = (-dz).reshape(-1)
                np.add.at(gc, np.repeat(U, negatives), cn[:, None] * gneg)
                np.add.at(gc, ker.reshape(-1), -cn[:, None] * gneg)

                gW = np.zeros_like(self.W)
                gb = np.zeros_like(self.b)
                for i in range(n):              # обратный проход: родитель (меньший индекс) -> детям
                    kids = self.children[i]
                    if not kids:
                        continue
                    gm = gc[i]
                    gW += np.outer(gm, cmean[i])
                    gb += gm
                    gc[list(kids)] += (self.W.T @ gm) / len(kids)
                gtheta = gc[self.leaves]

                step += 1
                m_t = b1 * m_t + (1 - b1) * gtheta; v_t = b2 * v_t + (1 - b2) * gtheta ** 2
                self.theta_leaf -= lr * (m_t / (1 - b1 ** step)) / (np.sqrt(v_t / (1 - b2 ** step)) + eps)
                m_w = b1 * m_w + (1 - b1) * gW; v_w = b2 * v_w + (1 - b2) * gW ** 2
                self.W -= lr * (m_w / (1 - b1 ** step)) / (np.sqrt(v_w / (1 - b2 ** step)) + eps)
                m_b = b1 * m_b + (1 - b1) * gb; v_b = b2 * v_b + (1 - b2) * gb ** 2
                self.b -= lr * (m_b / (1 - b1 ** step)) / (np.sqrt(v_b / (1 - b2 ** step)) + eps)

                ep_loss += loss
                nb += 1
            self.loss_history_.append(ep_loss / max(nb, 1))
        return self
