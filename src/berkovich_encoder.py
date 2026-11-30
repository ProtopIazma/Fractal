# ==============================================================================
# ФАЙЛ: berkovich_encoder.py
# НАЗНАЧЕНИЕ: Ядро энкодера θ(адрес)+ℓ(уровень): фит дистанции онтологии, routing-CE, merge/split.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — энкодер на линии Берковича: онтология как цель + континуум (тип-2/тип-3).

Закрывает два разрыва Stage 4 сразу:

  1. **Онтология как цель.** Обучение — прямой фит метрики к дистанции **онтологии**:
     целевое ``T(u, v) = depth(u) + depth(v) - 2 * depth(LCA(u, v))`` (граф-дистанция
     дерева), а не contrastive по случайным негативам.
  2. **Континуум Берковича.** Каждый узел — точка линии Берковича: центр-адрес
     ``digits = round(theta) mod q`` (тип-1 скелет) и **вещественный** уровень ``ℓ``
     (радиус ``q ** (-ℓ)``: ``ℓ`` целое — тип II, нецелое — тип III). Оптимизация идёт
     по ``theta`` и ``ℓ`` через гладкую ``soft_berkovich_metric`` (без STE по ``ℓ``).

Лосс: ``fit_weight * mean((d_B - T) ** 2) + route_weight * route_CE`` — L2-сурогат
(фит дистанции) + L1 prefix/routing-CE (иерархический softmax по ветвлениям, ``build_routes``).
Градиент аналитический (grad-check в тестах). При ``theta`` = истинные адреса и
``ℓ`` = истинные глубины ``d_B ≡ T`` (capability).
"""
from __future__ import annotations

from typing import List

import numpy as np

from src.berkovich_line import _k_soft_and_dk, center_diff_level, soft_berkovich_metric
from src.padic_base import require_prime

__all__ = [
    "BerkovichEncoder",
    "tree_targets",
    "build_routes",
    "build_routes_visible",
    "merge_berkovich_encoders",
    "split_berkovich_encoder",
]


def tree_targets(tree, pairs) -> np.ndarray:
    """Целевые дистанции онтологии для пар ``(u, v)``: граф-дистанция дерева."""
    out = np.empty(len(pairs), dtype=float)
    for k, (u, v) in enumerate(pairs):
        u, v = int(u), int(v)
        out[k] = float(tree.depth(u) + tree.depth(v) - 2 * tree.lca_depth(u, v))
    return out


def build_routes(tree, max_candidates: int = 32, seed: int = 0) -> dict:
    """Маршрутные запросы (prefix/routing-CE) из дерева — CSR-подобная структура.

    Для каждого узла ``v`` и каждого его уровня ``k`` (ветвление = предок ``v`` на
    глубине ``k``) запрос таков: истинный ребёнок ``t = ancestor(v, k+1)`` должен
    быть ближайшим среди **братьев** ``children(ancestor(v, k))``. Это иерархический
    softmax по ветвлению (L1-контракт), он напрямую оптимизирует ранжирование родителя.

    Возвращает: ``anchor`` (n_q,) — узлы-запросы; ``cand_ptr`` (n_q+1,) — границы
    кандидатов в ``cand``; ``cand`` (n_pairs,) — индексы кандидатов; ``target_pos`` (n_q,)
    — позиция истинного ребёнка в списке кандидатов. Родители с ветвлением 1 пропускаются
    (маршрутизировать нечего). У высоко-арных родителей кандидаты подсемплируются до
    ``max_candidates`` (истинный всегда включён, ставится первым).
    """
    rng = np.random.default_rng(seed)
    anchor, cand, cand_ptr, target_pos = [], [], [0], []
    for v in range(tree.n_nodes):
        path = tree.route(v)                      # [root, ..., v]
        for k in range(len(path) - 1):
            children = list(tree.children[path[k]])
            if len(children) < 2:
                continue
            t = path[k + 1]
            pos = children.index(t)
            if len(children) > max_candidates:
                others = [c for i, c in enumerate(children) if i != pos]
                keep = rng.choice(len(others), size=max_candidates - 1, replace=False)
                children = [t] + [others[int(j)] for j in keep]
                pos = 0
            anchor.append(v)
            cand.extend(children)
            cand_ptr.append(len(cand))
            target_pos.append(pos)
    return {
        "anchor": np.asarray(anchor, dtype=int),
        "cand": np.asarray(cand, dtype=int),
        "cand_ptr": np.asarray(cand_ptr, dtype=int),
        "target_pos": np.asarray(target_pos, dtype=int),
    }


def build_routes_visible(n_nodes: int, parent, max_candidates: int = 32, seed: int = 0) -> dict:
    """Маршрутные запросы по **видимому** графу (без утечки): ``parent[i]`` = родитель по обучающим
    рёбрам (``-1`` = корень компоненты леса). В отличие от ``build_routes`` (полное дерево), здесь
    ветвления берутся только из видимой структуры ⇒ корректно для held-out link-prediction.
    """
    parent = [int(p) for p in parent]
    children: List[List[int]] = [[] for _ in range(n_nodes)]
    for v in range(n_nodes):
        if parent[v] >= 0:
            children[parent[v]].append(v)
    rng = np.random.default_rng(seed)
    anchor, cand, cand_ptr, target_pos = [], [], [0], []
    for v in range(n_nodes):
        path: List[int] = []
        u = v
        while u != -1:
            path.append(u)
            u = parent[u]
        path = path[::-1]                       # [root_компоненты, ..., v]
        for k in range(len(path) - 1):
            par, t = path[k], path[k + 1]
            kids = list(children[par])
            if len(kids) < 2:
                continue
            pos = kids.index(t)
            if len(kids) > max_candidates:
                others = [c for i, c in enumerate(kids) if i != pos]
                keep = rng.choice(len(others), size=max_candidates - 1, replace=False)
                kids = [t] + [others[int(j)] for j in keep]
                pos = 0
            anchor.append(v)
            cand.extend(kids)
            cand_ptr.append(len(cand))
            target_pos.append(pos)
    return {
        "anchor": np.asarray(anchor, dtype=int),
        "cand": np.asarray(cand, dtype=int),
        "cand_ptr": np.asarray(cand_ptr, dtype=int),
        "target_pos": np.asarray(target_pos, dtype=int),
    }


class BerkovichEncoder:
    """Обучаемый энкодер-как-точки-Берковича (транздуктивный)."""

    def __init__(self, n_nodes: int, dim: int, q: int = 2,
                 beta: float = 4.0, tau: float = 0.5, seed: int = 0):
        if n_nodes <= 0:
            raise ValueError("n_nodes должен быть положительным")
        if dim <= 0:
            raise ValueError("dim должен быть положительным")
        require_prime(q, name="q")               # база p-адики обязана быть простой
        self.n_nodes = int(n_nodes)
        self.dim = int(dim)
        self.q = int(q)
        self.beta = float(beta)
        self.tau = float(tau)
        rng = np.random.default_rng(seed)
        self.theta = rng.normal(scale=0.1, size=(self.n_nodes, self.dim))
        self.level = rng.uniform(0.0, 0.5, size=self.n_nodes)
        self.loss_history_: List[float] = []

    # ---- чтение (жёсткое) ----

    def digits(self) -> np.ndarray:
        return np.mod(np.rint(self.theta).astype(np.int64), self.q)

    def effective_address(self, i: int, digits: np.ndarray = None) -> tuple:
        """Адрес узла ``i``: цифры, усечённые до длины ``round(level)`` (глубины).

        Длина адреса = уровень узла, поэтому узел-предок имеет более короткий адрес
        (совпадает с ``PadicTree.address`` при ``theta`` = истинные адреса).
        ``digits`` можно передать один раз (``self.digits()``) — иначе пересчитывается.
        """
        if digits is None:
            digits = self.digits()
        length = int(round(float(self.level[i])))
        length = max(0, min(length, self.dim))
        return tuple(int(x) for x in digits[i][:length])

    def hard_distance(self, i: int, j: int) -> float:
        i, j = int(i), int(j)
        if i == j:
            return 0.0
        first = center_diff_level(self.effective_address(i), self.effective_address(j))
        jl = min(float(self.level[i]), float(self.level[j]), float(first))
        return float((self.level[i] - jl) + (self.level[j] - jl))

    def dist_fn(self):
        """``dist_fn(i, j)`` для харнесса (``stage4_eval``); цифры/адреса считаются один раз."""
        digits = self.digits()
        addr = [self.effective_address(i, digits) for i in range(self.n_nodes)]
        level = np.asarray(self.level, dtype=float)

        def f(i, j):
            i, j = int(i), int(j)
            if i == j:
                return 0.0
            first = center_diff_level(addr[i], addr[j])
            jl = min(float(level[i]), float(level[j]), float(first))
            return float((level[i] - jl) + (level[j] - jl))

        return f

    def dp_fn(self):
        """``dist_fn`` по метрике ЧТЕНИЯ ``d_p``: ``q ** (-first_diff(effective_address))``.

        Это ультраметрика адреса (``0`` при совпадении адресов) — то, что реально
        «читается» из модели. Печатается рядом с ``d_B`` (цель обучения) в отчётах,
        чтобы разрыв «обучение ≠ чтение» был измеримым (см. README §3).
        """
        addr = [self.effective_address(i) for i in range(self.n_nodes)]
        q = self.q

        def f(i, j):
            i, j = int(i), int(j)
            a, b = addr[i], addr[j]
            if a == b:
                return 0.0
            return float(q ** (-center_diff_level(a, b)))

        return f

    # ---- инициализация из дерева (для capability-теста) ----

    def init_from_addresses(self, addresses, levels) -> "BerkovichEncoder":
        """Задать ``theta`` = адреса (дополнены нулями до ``dim``), ``level`` = глубины."""
        theta = np.zeros((self.n_nodes, self.dim))
        for i, addr in enumerate(addresses):
            addr = np.asarray(addr, dtype=float)
            theta[i, :addr.size] = addr
        self.theta = theta
        self.level = np.asarray(levels, dtype=float).copy()
        return self

    # ---- обучение (мягкое) ----

    def _d_and_grads(self, U: np.ndarray, V: np.ndarray):
        """Мягкая ``d_B`` для пар ``(U, V)`` и градиенты по ``θ`` и ``ℓ`` (по паре).

        Возвращает ``(d, gU, gV, glU, glV)``: ``d`` — ``(S,)``; ``gU/gV`` = ``∂d/∂θ_U``,
        ``∂d/∂θ_V`` формы ``(S, D)``; ``glU/glV`` = ``∂d/∂ℓ_U``, ``∂d/∂ℓ_V`` формы ``(S,)``.
        """
        k, dk = _k_soft_and_dk(self.theta[U] - self.theta[V], self.beta)   # (S,), (S, D)
        li, lj = self.level[U], self.level[V]
        d, w = soft_berkovich_metric(li, lj, k, self.tau)                 # (S,), (S, 3)
        glU = 1.0 - 2.0 * w[:, 0]
        glV = 1.0 - 2.0 * w[:, 1]
        gdelta = (-2.0 * w[:, 2])[:, None] * dk                           # ∂d/∂(θ_U − θ_V)
        return d, gdelta, -gdelta, glU, glV

    def _loss_and_grad(self, U: np.ndarray, V: np.ndarray, T: np.ndarray):
        """Фит-лосс ``mean((d_B − T)²)`` и его градиенты (L2-сурогат из контракта)."""
        d, gU, gV, glU, glV = self._d_and_grads(U, V)
        resid = d - np.asarray(T, dtype=float)
        loss = float(np.mean(resid * resid))
        coef = 2.0 * resid / len(U)
        gtheta = np.zeros_like(self.theta)
        np.add.at(gtheta, U, coef[:, None] * gU)
        np.add.at(gtheta, V, coef[:, None] * gV)
        glevel = np.zeros_like(self.level)
        np.add.at(glevel, U, coef * glU)
        np.add.at(glevel, V, coef * glV)
        return loss, gtheta, glevel

    def _route_loss_and_grad(self, routes: dict):
        """Prefix/routing-CE: иерархический softmax по ветвлениям (L1-контракт).

        Для запроса ``q`` (anchor ``v``, кандидаты — братья, истинный ребёнок ``t``):
        ``logits_c = -d_B(v,c)/τ``; ``L = mean_q [ d_B(v,t)/τ + logsumexp_c(-d_B(v,c)/τ) ]``.
        Градиент — через ``∂d_B/∂(θ,ℓ)`` (``_d_and_grads``) с весами ``(1_{c=t} − P_c)/(n_q·τ)``.
        """
        anchor, cand = routes["anchor"], routes["cand"]
        cand_ptr, target_pos = routes["cand_ptr"], routes["target_pos"]
        nq = anchor.shape[0]
        if nq == 0:
            return 0.0, np.zeros_like(self.theta), np.zeros_like(self.level)
        counts = np.diff(cand_ptr)
        offsets = cand_ptr[:-1]
        anchor_rep = np.repeat(anchor, counts)          # anchor по каждому кандидату
        d, gU, gV, glU, glV = self._d_and_grads(anchor_rep, cand)
        neg = -d / self.tau
        mx = np.maximum.reduceat(neg, offsets)
        e = np.exp(neg - np.repeat(mx, counts))
        S = np.add.reduceat(e, offsets)
        logZ = np.log(S) + mx
        P = e / np.repeat(S, counts)
        target_flat = offsets + target_pos
        is_t = np.zeros_like(d)
        is_t[target_flat] = 1.0
        loss = float(np.mean(d[target_flat] / self.tau + logZ))
        a = (is_t - P) / (nq * self.tau)
        gtheta = np.zeros_like(self.theta)
        np.add.at(gtheta, anchor_rep, a[:, None] * gU)
        np.add.at(gtheta, cand, a[:, None] * gV)
        glevel = np.zeros_like(self.level)
        np.add.at(glevel, anchor_rep, a * glU)
        np.add.at(glevel, cand, a * glV)
        return loss, gtheta, glevel

    def fit(self, pairs, targets, epochs: int = 200, lr: float = 0.05,
            batch: int = 2048, seed: int = 0, routes: dict = None,
            route_weight: float = 0.0, fit_weight: float = 1.0) -> "BerkovichEncoder":
        """Adam по ``θ`` (адрес) и ``ℓ`` (уровень/радиус) к цели ``targets``.

        Лосс: ``fit_weight * mean((d_B − T)²) + route_weight * route_CE`` (L2-сурогат +
        L1 prefix/routing-CE). Роут-член считается раз в эпоху (полный батч запросов из
        ``build_routes``) и применяется отдельным шагом Adam.
        """
        pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
        targets = np.asarray(targets, dtype=float)
        use_route = (routes is not None and route_weight > 0.0
                     and routes["anchor"].shape[0] > 0)
        if pairs.shape[0] == 0 and not use_route:
            return self
        rng = np.random.default_rng(seed)
        m_t = np.zeros_like(self.theta); v_t = np.zeros_like(self.theta)
        m_l = np.zeros_like(self.level); v_l = np.zeros_like(self.level)
        b1, b2, eps = 0.9, 0.999, 1e-8
        step = 0
        self.loss_history_ = []

        def adam(gtheta, glevel):
            nonlocal m_t, v_t, m_l, v_l, step
            step += 1
            m_t = b1 * m_t + (1 - b1) * gtheta
            v_t = b2 * v_t + (1 - b2) * gtheta * gtheta
            self.theta -= lr * (m_t / (1 - b1 ** step)) / (np.sqrt(v_t / (1 - b2 ** step)) + eps)
            m_l = b1 * m_l + (1 - b1) * glevel
            v_l = b2 * v_l + (1 - b2) * glevel * glevel
            self.level -= lr * (m_l / (1 - b1 ** step)) / (np.sqrt(v_l / (1 - b2 ** step)) + eps)
            np.clip(self.level, 0.0, None, out=self.level)       # ℓ >= 0 (радиус <= 1)

        for _ in range(epochs):
            ep_loss, nb = 0.0, 0
            if pairs.shape[0]:
                perm = rng.permutation(pairs.shape[0])
                for s in range(0, pairs.shape[0], batch):
                    idx = perm[s:s + batch]
                    loss, gtheta, glevel = self._loss_and_grad(
                        pairs[idx, 0], pairs[idx, 1], targets[idx])
                    adam(fit_weight * gtheta, fit_weight * glevel)
                    ep_loss += fit_weight * loss
                    nb += 1
            if use_route:
                rl, gtheta, glevel = self._route_loss_and_grad(routes)
                adam(route_weight * gtheta, route_weight * glevel)
                ep_loss += route_weight * rl
                nb += 1
            self.loss_history_.append(ep_loss / max(nb, 1))
        return self


# ---- параллельное обучение на разных машинах: точное слияние/разделение (I12/I13) ----

def merge_berkovich_encoders(encoders):
    """M1 для ``BerkovichEncoder``: слить поддеревья под общий (новый) корень — **точно**.

    Каждой группе ``g`` даётся собственный первый разряд (``= g``), исходные координаты
    ``theta`` сдвигаются на разряд, а уровень ``ell`` повышается ровно на ``1`` (новый
    корень). Тогда для любых ``u, v`` **внутри** группы ``g`` путевая метрика ``d_B``
    сохраняется **точно** (адрес и уровень сдвинуты согласованно; ``round(ℓ+1)=round(ℓ)+1``),
    а **между** разными группами ``d_B = ℓ_u + ℓ_v + 2`` (первый разряд отличается).
    Следствие: ранги (и MRR) внутри групп не меняются ⇒ обучение групп на разных машинах
    + слияние == совместное обучение (для структуры внутри групп); точная декомпозиция I12.

    Требуется одна база ``q`` и одна ``dim`` у всех энкодеров; число групп <= ``q``.
    Возвращает ``(merged, sizes)``; узлы группы ``g`` — индексы ``[offset_g, offset_g+sizes[g])``.
    """
    encoders = list(encoders)
    if not encoders:
        raise ValueError("нет энкодеров для слияния")
    q = encoders[0].q
    dim = encoders[0].dim
    if any(e.q != q for e in encoders):
        raise ValueError("у всех энкодеров должна быть одна база q")
    if any(e.dim != dim for e in encoders):
        raise ValueError("для точного round-trip у всех энкодеров должна быть одна dim")
    if len(encoders) > q:
        raise ValueError(f"число групп {len(encoders)} превышает базу q={q}")
    rows, levels = [], []
    for g, e in enumerate(encoders):
        block = np.zeros((e.n_nodes, dim + 1))
        block[:, 0] = float(g)                       # фиксированный первый разряд группы
        block[:, 1:1 + dim] = e.theta
        rows.append(block)
        levels.append(np.asarray(e.level, dtype=float) + 1.0)   # под новый корень (+1 уровень)
    merged = BerkovichEncoder(sum(e.n_nodes for e in encoders), dim=dim + 1, q=q,
                              beta=encoders[0].beta, tau=encoders[0].tau, seed=0)
    merged.theta = np.vstack(rows)
    merged.level = np.concatenate(levels)
    merged.loss_history_ = []
    return merged, [e.n_nodes for e in encoders]


def split_berkovich_encoder(merged, sizes):
    """Обратная к ``merge_berkovich_encoders``: снять первый разряд и понизить уровень на 1.

    Точный round-trip: ``split(merge(A, B))[g]`` совпадает с исходными ``theta`` и ``level``.
    Это позволяет продолжать группы параллельно/рекурсивно после слияния (I13).
    """
    total = int(sum(sizes))
    if total != merged.n_nodes:
        raise ValueError(f"sum(sizes)={total} != merged.n_nodes={merged.n_nodes}")
    out = []
    off = 0
    for s in sizes:
        block = np.array(merged.theta[off:off + s, 1:], dtype=float)
        level = np.asarray(merged.level[off:off + s], dtype=float) - 1.0
        e = BerkovichEncoder(int(s), dim=merged.dim - 1, q=merged.q,
                             beta=merged.beta, tau=merged.tau, seed=0)
        e.theta = block
        e.level = np.clip(level, 0.0, None)
        e.loss_history_ = []
        out.append(e)
        off += int(s)
    return out
