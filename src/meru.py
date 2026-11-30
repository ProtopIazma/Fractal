# ==============================================================================
# ФАЙЛ: meru.py
# НАЗНАЧЕНИЕ: MERU-конусы в шаре Пуанкаре для частичного порядка (DAG).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""MERU-конусы (Deshpande et al. 2023) в шаре Пуанкаре — эмбеддинги частичного порядка.

Узел ``i`` имеет позицию ``x_i`` в шаре Пуанкаре (``|x_i| < 1``) и полуапертуру ``alpha_i``.
Оценка (дифференцируемая, без ``arccos``):

    score(i, j) = cos( angle при x_i между (0 - x_i) и (x_j - x_i) ) - cos(alpha_i)

``i`` — предок ``j`` (по is-a) ⟺ ``score(i, j) >= 0`` (конус ``i`` накрывает ``j``). Обучение —
контрастив по рёбрам ``(child, parent)``: ``score(parent, child)`` должна быть выше, чем у
негативов. Градиент аналитический (grad-check в тестах). MERU обрабатывает **DAG** (частичный
порядок) напрямую, без «разворачивания» в дерево.
"""
from __future__ import annotations

from typing import List

import numpy as np

__all__ = ["MERUEmbedding"]


def _project(emb: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Проекция строк в открытый шар радиуса 1 (Пуанкаре)."""
    lim = 1.0 - eps
    n = np.linalg.norm(emb, axis=1, keepdims=True)
    scale = np.where(n >= lim, lim / np.maximum(n, 1e-12), 1.0)
    return emb * scale


class MERUEmbedding:
    """Конусные эмбеддинги (MERU) в шаре Пуанкаре для частичного порядка."""

    def __init__(self, n_nodes: int, dim: int = 8, seed: int = 0,
                 alpha_min: float = 0.2, alpha_max: float = 1.3, eps: float = 1e-6):
        if n_nodes <= 0 or dim <= 0:
            raise ValueError("n_nodes и dim должны быть положительными")
        rng = np.random.default_rng(seed)
        self.emb = _project(rng.normal(scale=0.3, size=(n_nodes, dim)), eps)
        self.alpha = rng.uniform(alpha_min, alpha_max, size=n_nodes)
        self.eps = float(eps)
        self.dim = int(dim)
        self.n_nodes = int(n_nodes)
        self.loss_history_: List[float] = []

    def _score_and_grads(self, P: np.ndarray, C: np.ndarray):
        """score(P, C) и градиенты по ``x_P``, ``x_C``, ``alpha_P`` (по паре).

        score = A/B - cos(alpha_P), ``u = x_P`` (радиальное наружу), ``w = x_C - x_P``,
        ``A = u·w``, ``B = |u||w|``. Возвращает ``(s, gP, gC, gaP)``.
        """
        xp, xc = self.emb[P], self.emb[C]
        u = xp
        w = xc - xp
        nu = np.maximum(np.linalg.norm(u, axis=1), self.eps)
        nw = np.maximum(np.linalg.norm(w, axis=1), self.eps)
        A = np.sum(u * w, axis=1)
        B = nu * nw
        s = A / B - np.cos(self.alpha[P])
        gP = ((xc - 2.0 * xp) / B[:, None]
              - (A / B ** 2)[:, None] * ((nw / nu)[:, None] * u - (nu / nw)[:, None] * w))
        gC = u / B[:, None] - (A / B ** 2)[:, None] * (nu / nw)[:, None] * w
        gaP = np.sin(self.alpha[P])
        return s, gP, gC, gaP

    def score(self, i: int, j: int) -> float:
        s, _, _, _ = self._score_and_grads(np.array([int(i)]), np.array([int(j)]))
        return float(s[0])

    def entailment(self, i: int, j: int) -> float:
        """Полуапертура минус угол (в радианах); ``>= 0`` ⟺ ``i`` — предок ``j``."""
        xp, xc = self.emb[int(i)], self.emb[int(j)]
        u = xp
        w = xc - xp
        nu = max(float(np.linalg.norm(u)), self.eps)
        nw = max(float(np.linalg.norm(w)), self.eps)
        cos = float(np.clip(np.dot(u, w) / (nu * nw), -1.0, 1.0))
        return float(self.alpha[int(i)] - np.arccos(cos))

    def dist_fn(self):
        """Для харнесса link-prediction: ``dist_fn(child, cand) = -score(cand, child)``.

        Кандидат-предок, лучше всего накрывающий ``child`` конусом, получает наименьшее
        значение ⇒ ранжируется первым (``score`` асимметрична).
        """
        return lambda i, j: -self.score(int(j), int(i))

    def fit(self, edges, negatives: int = 5, epochs: int = 100, lr: float = 0.05,
            seed: int = 0, batch: int = 1024) -> "MERUEmbedding":
        """Контрастив по рёбрам ``(child, parent)``: ``score(parent, child) > score(neg, child)``."""
        arr = np.asarray(list(edges), dtype=int).reshape(-1, 2)
        if arr.shape[0] == 0:
            return self
        rng = np.random.default_rng(seed)
        self.loss_history_ = []
        for _ in range(epochs):
            perm = rng.permutation(arr.shape[0])
            ep, nb = 0.0, 0
            for s0 in range(0, arr.shape[0], batch):
                idx = perm[s0:s0 + batch]
                C = arr[idx, 0]
                P = arr[idx, 1]
                neg = rng.integers(0, self.n_nodes, size=(len(idx), negatives))
                sp, gPp, gCp, gaP = self._score_and_grads(P, C)
                Cn = np.repeat(C, negatives)
                Nf = neg.reshape(-1)
                sn, gN, gCn, gaN = self._score_and_grads(Nf, Cn)
                sn = sn.reshape(len(idx), negatives)
                delta = sp[:, None] - sn
                loss = float(np.mean(np.logaddexp(0.0, -delta)))
                ddelta = 1.0 / (1.0 + np.exp(-delta)) - 1.0            # ∂L/∂Δ = σ(Δ) - 1
                cp = ddelta.sum(axis=1)
                cnf = (-ddelta).reshape(-1)
                gx = np.zeros_like(self.emb)
                ga = np.zeros(self.n_nodes)
                np.add.at(gx, P, cp[:, None] * gPp)
                np.add.at(gx, C, cp[:, None] * gCp)
                np.add.at(ga, P, cp * gaP)
                np.add.at(gx, Nf, cnf[:, None] * gN)
                np.add.at(gx, Cn, cnf[:, None] * gCn)
                np.add.at(ga, Nf, cnf * gaN)
                self.emb -= lr * gx
                self.emb = _project(self.emb, self.eps)
                self.alpha = np.clip(self.alpha - lr * ga, 0.05, np.pi / 2 - 0.05)
                ep += loss
                nb += 1
            self.loss_history_.append(ep / max(nb, 1))
        return self
