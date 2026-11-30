# ==============================================================================
# ФАЙЛ: padic_combine.py
# НАЗНАЧЕНИЕ: Общий фрактальный оператор combine W: координата родителя из детей.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — общий (фрактальный) оператор combine (вариант 1).

Одна обучаемая аффинная карта ``W`` (D×D) + ``b``, **общая на всех уровнях**, отображает
агрегат координат детей в координату родителя:
    coord(v) = round( W @ mean_{c∈children(v)} coord(c) + b )   (mod q).
Если одна ``W`` объясняет всю иерархию, иерархия **фрактальна** относительно одного ядра (I10),
а параметров у неё ``O(D^2)`` вместо ``O(n·D)``. Внутренние узлы, не виденные при обучении,
**выводятся** из детей (обобщение, недоступное per-node моделям).

Обучение ``W`` — закрытая форма (ridge least squares), т.к. ``W`` аффинна. Реализация без
autograd/torch.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from src.padic_base import require_prime
from src.padic_object import PadicTree

__all__ = [
    "SharedCombine",
    "address_coords",
    "children_aggregate_pairs",
    "derive_internal",
]


class SharedCombine:
    """Общий фрактальный оператор ``W`` (D×D) + ``b`` (D), один на все уровни."""

    def __init__(self, dim: int, q: int = 2):
        if dim <= 0:
            raise ValueError("dim должен быть положительным")
        self.dim = int(dim)
        self.q = require_prime(q, name="q")      # база p-адики обязана быть простой
        self.W = np.zeros((self.dim, self.dim))
        self.b = np.zeros(self.dim)

    @property
    def n_params(self) -> int:
        return self.dim * self.dim + self.dim

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return X @ self.W.T + self.b

    def predict_round(self, X) -> np.ndarray:
        return np.mod(np.rint(self.predict(X)).astype(np.int64), self.q)

    def fit(self, X, Y, ridge: float = 1e-6) -> "SharedCombine":
        """Ridge-регрессия ``X @ W.T + b ≈ Y`` (закрытая форма). X, Y: (m, D)."""
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if X.shape[0] == 0:
            return self
        A = np.hstack([X, np.ones((X.shape[0], 1))])
        reg = np.eye(A.shape[1]) * ridge
        reg[-1, -1] = 0.0                     # не штрафуем bias
        theta = np.linalg.solve(A.T @ A + reg, A.T @ Y)
        self.W = theta[: self.dim, :].T
        self.b = theta[self.dim, :]
        return self

    def residual(self, X, Y) -> float:
        return float(np.mean(np.abs(self.predict(X) - np.asarray(Y, dtype=float))))

    def digit_accuracy(self, X, Y) -> float:
        pred = self.predict_round(X)
        return float(np.mean(pred == np.asarray(Y).astype(np.int64)))


def address_coords(tree: PadicTree, dim: int = None) -> np.ndarray:
    """Координаты узлов как цифровые векторы адресов, дополненные нулями до ``dim``."""
    if dim is None:
        dim = max(1, tree.max_depth)
    out = np.zeros((tree.n_nodes, dim), dtype=float)
    for i in range(tree.n_nodes):
        addr = tree.address(i)
        out[i, :len(addr)] = addr
    return out


def children_aggregate_pairs(tree: PadicTree, dim: int = None,
                             nodes=None) -> Tuple[np.ndarray, np.ndarray]:
    """Пары (агрегат координат детей, координата родителя) для внутренних узлов."""
    coords = address_coords(tree, dim)
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for v in range(tree.n_nodes):
        kids = tree.children[v]
        if not kids:
            continue
        if nodes is not None and v not in nodes:
            continue
        xs.append(coords[list(kids)].mean(axis=0))
        ys.append(coords[v])
    if not xs:
        d = coords.shape[1]
        return np.zeros((0, d)), np.zeros((0, d))
    return np.vstack(xs), np.vstack(ys)


def derive_internal(tree: PadicTree, W: SharedCombine, v: int, dim: int = None) -> np.ndarray:
    """Вывести координату внутреннего узла ``v`` из детей (predict_round)."""
    coords = address_coords(tree, dim)
    kids = tree.children[v]
    if not kids:
        raise ValueError("узел-лист: выводить не из чего")
    agg = coords[list(kids)].mean(axis=0)[None, :]
    return W.predict_round(agg)[0]
