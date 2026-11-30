# ==============================================================================
# ФАЙЛ: padic_encoder.py
# НАЗНАЧЕНИЕ: Плоский обучаемый p-адический энкодер (A1/L1) — baseline-сравнение.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — обучаемое размещение позиций (A1/L1): p-адическая ультраметрия.

Каждый концепт ``i`` имеет обучаемый вектор ``θ_i ∈ R^D``. Эффективные цифры (адрес):
``digit_k = round(θ_{i,k}) mod q``. Ультраметрика чтения:
    d_p(i, j) = q ** (-lca_level),  lca_level = первый различающийся разряд (0 если совпали).

Обучение — contrastive по **мягкой** (дифференцируемой) версии d_p:
    d_soft = Σ_k (Π_{l<k} agree_l)(1 - agree_k) q^{-k},   agree_l = exp(-β (Δθ_l)^2),
то есть «вероятность первого различия на уровне k», взвешенная ``q^{-k}``.
Градиент аналитический (см. ``_soft_and_delta``), θ обновляется Adam.

Соответствует контракту: A1 (позиция-параметр), представление C (цифры mod q + θ),
L1 (contrastive; tie-группы притягиваются). Инициализация — случайная (I1, без утечки).
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import numpy as np

from src.padic_base import require_prime

__all__ = ["PadicEncoder", "merge_encoders", "split_encoders"]


class PadicEncoder:
    """Обучаемый p-адический ультраметрический энкодер (транздуктивный)."""

    def __init__(self, n_nodes: int, dim: int, q: int = 2, beta: float = 4.0, seed: int = 0):
        if n_nodes <= 0:
            raise ValueError("n_nodes должен быть положительным")
        if dim <= 0:
            raise ValueError("dim должен быть положительным")
        require_prime(q, name="q")               # база p-адики обязана быть простой
        self.n_nodes = int(n_nodes)
        self.dim = int(dim)
        self.q = int(q)
        self.beta = float(beta)
        rng = np.random.default_rng(seed)
        self.theta = rng.normal(scale=0.1, size=(self.n_nodes, self.dim))
        self.loss_history_: List[float] = []

    # ---- чтение (жёсткое) ----

    def digits(self) -> np.ndarray:
        return np.mod(np.rint(self.theta).astype(np.int64), self.q)

    def hard_distance(self, i: int, j: int) -> float:
        i, j = int(i), int(j)
        if i == j:
            return 0.0
        a, b = self.digits()[i], self.digits()[j]
        diff = np.flatnonzero(a != b)
        if diff.size == 0:
            return 0.0
        return float(self.q ** (-int(diff[0])))

    def distance_matrix(self) -> np.ndarray:
        n = self.n_nodes
        m = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                m[i, j] = m[j, i] = self.hard_distance(i, j)
        return m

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

    # ---- обучение (мягкое) ----

    def _soft_and_delta(self, theta: np.ndarray, U, V):
        """Мягкая d_soft для пар (U, V) и ∂d/∂Δ (per-pair), Δ = θ_U − θ_V."""
        a = theta[U]
        b = theta[V]
        delta = a - b                                   # (S, D)
        agree = np.exp(-self.beta * delta * delta)      # (S, D)
        before = np.ones_like(agree)
        if self.dim > 1:
            before[:, 1:] = np.cumprod(agree, axis=1)[:, :-1]
        w = float(self.q) ** (-np.arange(self.dim))      # (D,)
        tail = before * (1.0 - agree) * w               # (S, D)
        d = tail.sum(axis=1)                            # (S,)
        rev = np.cumsum(tail[:, ::-1], axis=1)[:, ::-1]
        suf = rev - tail                                # Σ_{k>l} tail_k
        grad_delta = -2.0 * self.beta * delta * (suf - agree * before * w)
        return d, grad_delta

    def fit(self, edges: Iterable[Sequence[int]], negatives: int = 5, epochs: int = 200,
            lr: float = 0.05, seed: int = 0, margin: float = 0.5, batch: int = 1024,
            groups: Optional[Iterable[Sequence[int]]] = None,
            group_weight: float = 1.0) -> "PadicEncoder":
        edge_arr = np.asarray(list(edges), dtype=int).reshape(-1, 2)
        if edge_arr.shape[0] == 0:
            return self
        groups = [list(g) for g in (groups or []) if len(g) >= 2]
        theta = self.theta
        m_adam = np.zeros_like(theta)
        v_adam = np.zeros_like(theta)
        b1, b2, eps = 0.9, 0.999, 1e-8
        rng = np.random.default_rng(seed)
        self.loss_history_ = []
        step = 0

        for _ in range(epochs):
            perm = rng.permutation(edge_arr.shape[0])
            ep_loss, n_batches = 0.0, 0
            for s in range(0, edge_arr.shape[0], batch):
                idx = perm[s:s + batch]
                U = edge_arr[idx, 0]
                V = edge_arr[idx, 1]
                ker = rng.integers(0, self.n_nodes, size=(len(idx), negatives))

                d_pos, delta_pos = self._soft_and_delta(theta, U, V)
                d_neg, delta_neg = self._soft_and_delta(
                    theta, np.repeat(U, negatives), ker.reshape(-1))
                d_neg = d_neg.reshape(len(idx), negatives)
                delta_neg = delta_neg.reshape(-1, self.dim)

                z = d_pos[:, None] + margin - d_neg         # (S, K)
                sigma = 1.0 / (1.0 + np.exp(-z))
                loss = float(np.logaddexp(0.0, z).mean())
                dz = sigma / (len(idx) * negatives)         # ∂loss/∂z

                grad = np.zeros_like(theta)
                cp = dz.sum(axis=1)                         # (S,)
                np.add.at(grad, U, cp[:, None] * delta_pos)
                np.add.at(grad, V, -cp[:, None] * delta_pos)
                cn = (-dz).reshape(-1)                      # (S*K,)
                urep = np.repeat(U, negatives)
                kflat = ker.reshape(-1)
                np.add.at(grad, urep, cn[:, None] * delta_neg)
                np.add.at(grad, kflat, -cn[:, None] * delta_neg)

                if groups:                                  # tie: адреса -> совпадение
                    gu, gv = [], []
                    for g in groups:
                        for a in range(1, len(g)):
                            gu.append(g[0]); gv.append(g[a])
                    gu = np.asarray(gu); gv = np.asarray(gv)
                    gd, gdelta = self._soft_and_delta(theta, gu, gv)
                    loss += group_weight * float(gd.mean())
                    gc = (group_weight / len(gu)) * np.ones_like(gd)
                    np.add.at(grad, gu, gc[:, None] * gdelta)
                    np.add.at(grad, gv, -gc[:, None] * gdelta)

                step += 1
                m_adam = b1 * m_adam + (1 - b1) * grad
                v_adam = b2 * v_adam + (1 - b2) * grad * grad
                m_hat = m_adam / (1 - b1 ** step)
                v_hat = v_adam / (1 - b2 ** step)
                theta = theta - lr * m_hat / (np.sqrt(v_hat) + eps)

                ep_loss += loss
                n_batches += 1

            self.theta = theta
            self.loss_history_.append(ep_loss / max(n_batches, 1))
        return self


def merge_encoders(encoders):
    """M1 для обучаемых энкодеров: **фрактальное** слияние (точное, из ламинарности).

    Каждой группе ``g`` назначается собственный первый разряд (= ``g``); исходные
    координаты сдвигаются на один разряд. Тогда для любых ``u, v`` внутри группы ``g``:
        d_p^merged(u, v) = d_p^g(u, v) / q        (масштабная инвариантность, I11),
    а между разными группами ``d_p = 1`` (различие первого разряда). Значит ранги
    (и MRR) внутри групп сохраняются точно, а кросс-групповые кандидаты не мешают.

    Возвращает ``(merged, sizes)``, где ``sizes[g]`` — число узлов группы ``g``;
    узлы группы ``g`` занимают индексы ``[offset_g, offset_g + sizes[g])``.
    """
    encoders = list(encoders)
    if not encoders:
        raise ValueError("нет энкодеров для слияния")
    q = encoders[0].q
    if any(e.q != q for e in encoders):
        raise ValueError("у всех энкодеров должна быть одна база q")
    k = len(encoders)
    if k > q:
        raise ValueError(f"число групп {k} превышает базу q={q}")
    dim = max(e.dim for e in encoders) + 1
    rows = []
    for g, e in enumerate(encoders):
        block = np.zeros((e.n_nodes, dim))
        block[:, 0] = float(g)                      # фиксированный первый разряд группы
        block[:, 1:1 + e.dim] = e.theta
        rows.append(block)
    merged = PadicEncoder(int(sum(e.n_nodes for e in encoders)), dim=dim, q=q, seed=0)
    merged.theta = np.vstack(rows)
    merged.loss_history_ = []
    return merged, [e.n_nodes for e in encoders]


def split_encoders(merged: PadicEncoder, sizes):
    """Обратная к ``merge_encoders``: разбить на группы, снимая назначенный первый разряд.

    Возвращает список энкодеров, равных исходным (θ совпадают), т.е. ``merge`` ↔ ``split`` —
    точный round-trip. Это позволяет продолжать группы параллельно/рекурсивно.
    """
    total = int(sum(sizes))
    if total != merged.n_nodes:
        raise ValueError(f"sum(sizes)={total} != merged.n_nodes={merged.n_nodes}")
    out = []
    off = 0
    for s in sizes:
        block = np.array(merged.theta[off:off + s, 1:], dtype=float)   # снять первый разряд
        e = PadicEncoder(int(s), dim=merged.dim - 1, q=merged.q, seed=0)
        e.theta = block
        e.loss_history_ = []
        out.append(e)
        off += int(s)
    return out



