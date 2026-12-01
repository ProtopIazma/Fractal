# ==============================================================================
# ФАЙЛ: padic_growth.py
# НАЗНАЧЕНИЕ: Γ_p-релаксация (gamma_snap) и рост дерева по остатку+MDL (grow_tree).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Γ_p-релаксация и рост p-адического дерева по остатку + MDL (контракт G4, I9).

Дерево **растёт при обучении**: жадно разбиваем листья на ``q`` детей, принимая разбиение
только если падает стоимость

    cost = Σ_{i<j} (d_p(i,j) − D*_ij)^2 + λ · n_nodes     (MDL-регуляризатор),

где ``D*`` — целевая дистанция (p-адическая ультраметрика данных). ``Γ_p``-релаксация сажает
узлы на скелет линии Берковича: уровни ``ℓ`` квантуются в ``q^ℤ`` (точки типа II), поэтому
``d_p = q^{−depth(LCA)}`` читается как «настоящая» p-адика, а не как вещественный суррогат.

Разбиение предлагается по геометрии цели: классическое MDS целевой матрицы + q-средние (свои,
numpy). Это *дивергентная* кластеризация (сверху вниз), а не синтетическая иерархия.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from src.padic_object import PadicTree

__all__ = ["gamma_snap", "grow_tree", "growth_cost"]


def gamma_snap(levels) -> np.ndarray:
    """Γ_p-релаксация: уровни ``ℓ`` → ближайшее целое (точки **типа II**).

    ``r = q ** (-ℓ)``; условие ``r ∈ q^ℤ`` равносильно ``ℓ ∈ ℤ`` и **не зависит** от ``q``,
    поэтому параметр ``q`` не нужен: снап — это округление уровня к целому.
    """
    return np.rint(np.asarray(levels, dtype=float)).astype(float)


def _mds(D: np.ndarray, k: int) -> np.ndarray:
    """Классическое MDS: координаты ``(m, k)`` из матрицы расстояний ``D``."""
    m = D.shape[0]
    J = np.eye(m) - np.ones((m, m)) / m
    B = -0.5 * J @ (D ** 2) @ J
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:max(1, min(k, m - 1))]
    w = np.clip(w[idx], 0.0, None)
    return V[:, idx] * np.sqrt(w)[None, :]


def _qmeans1d(x: np.ndarray, q: int, iters: int = 50) -> np.ndarray:
    """1-мерные q-средние (Ллойд) с кван тильной инициализацией (устойчиво к локальным минимумам).

    Для древесных (ультраметрических) метрик ведущая координата MDS — правильный сепаратор
    верхнего разбиения; кван тильный старт не даёт выродиться в плохую кластеризацию.
    """
    x = np.asarray(x, dtype=float).ravel()
    m = x.size
    if m <= q:
        return np.arange(m) % q
    C = np.quantile(x, (np.arange(q) + 0.5) / q).astype(float)
    lab = np.zeros(m, dtype=int)
    for _ in range(iters):
        new = np.abs(x[:, None] - C[None, :]).argmin(axis=1)
        newC = np.array([x[new == j].mean() if (new == j).any() else C[j] for j in range(q)])
        if np.array_equal(new, lab) and np.allclose(newC, C):
            lab = new
            break
        lab, C = new, newC
    return lab


def _depths_and_leaves(node_sets: List[set], parent: List[int]):
    """Глубины узлов и флаги листьев (общий помощник для метрики и подгонки ``ell``)."""
    nv = len(node_sets)
    depth = [0] * nv
    for v in range(nv):
        if parent[v] != -1:
            depth[v] = depth[parent[v]] + 1
    is_leaf = [True] * nv
    for v in range(nv):
        if parent[v] != -1:
            is_leaf[parent[v]] = False
    return depth, is_leaf


def _leaf_of_item(node_sets: List[set], is_leaf, m: int) -> np.ndarray:
    """Индекс узла-листа, содержащего item (самый глубокий узел; у ламинарного семейства — лист)."""
    leaf_id = np.full(m, -1, dtype=np.int64)
    for v in range(len(node_sets)):
        if not is_leaf[v]:
            continue
        for i in node_sets[v]:
            leaf_id[i] = v
    return leaf_id


def _dp_from_nodes(node_sets: List[set], parent: List[int], m: int, q: int,
                   leaf_ell: float = 0.0, ell_of: dict = None) -> np.ndarray:
    """Матрица ``d_p`` между item'ами (векторизованно; ``O(Σ|S_v|²)`` вместо ``O(nv·m²)``).

    ``d_p(i,j) = q^{-depth(LCA(i,j))}``, где LCA — самый глубокий узел, содержащий оба item'а.
    Если этот узел — **лист**, применяется «мягкий остаток» (точка **типа III**): общий
    ``leaf_ell`` и/или пер-листовой ``ell_of`` (``{узел-лист: ell}``) ⇒ ``q^{-(depth+ell)}``.
    При нулевых остатках — жёсткая модель (``d_p = 0`` для items в одном листе).

    Реализация: для узлов в порядке убывания глубины заполняем блок ``[S_v × S_v]`` значением
    ``depth(v)``, если он ещё не заполнен (то есть для пар, чей LCA — именно ``v``).
    """
    depth, is_leaf = _depths_and_leaves(node_sets, parent)
    nv = len(node_sets)

    lca = np.full((m, m), -1.0)
    for v in sorted(range(nv), key=lambda u: -depth[u]):
        idx = np.fromiter(sorted(node_sets[v]), dtype=np.int64, count=len(node_sets[v]))
        if idx.size == 0:
            continue
        block = lca[np.ix_(idx, idx)]
        lca[np.ix_(idx, idx)] = np.where(block < 0.0, float(depth[v]), block)

    D = np.power(float(q), -np.clip(lca, 0.0, None))
    leaf_id = _leaf_of_item(node_sets, is_leaf, m)
    leaf_depth = np.array([depth[int(v)] if v >= 0 else 0 for v in leaf_id], dtype=float)
    ell_i = np.full(m, float(leaf_ell))
    if ell_of:
        for i in range(m):
            e = ell_of.get(int(leaf_id[i]))
            if e:
                ell_i[i] = float(e)
    same = leaf_id[:, None] == leaf_id[None, :]
    if np.any(ell_i > 0.0):
        D = np.where(same, np.power(float(q), -(leaf_depth[:, None] + ell_i[:, None])), D)
    else:
        D = np.where(same, 0.0, D)
    np.fill_diagonal(D, 0.0)
    return D


def _qmeans_nd(X: np.ndarray, q: int, iters: int = 50, seed: int = 0) -> np.ndarray:
    """q-средние (Ллойд) в ``n``-мерном пространстве с инициализацией k-means++."""
    X = np.asarray(X, dtype=float)
    m = X.shape[0]
    if m <= q:
        return np.arange(m) % q
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(m)]]
    for _ in range(1, q):
        d2 = np.min(np.stack([((X - c) ** 2).sum(axis=1) for c in C]), axis=0)
        tot = float(d2.sum())
        C.append(X[rng.choice(m, p=d2 / tot)] if tot > 0 else X[rng.integers(m)])
    C = np.asarray(C, dtype=float)
    lab = np.zeros(m, dtype=int)
    for _ in range(iters):
        new = np.argmin(((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=-1), axis=1)
        if np.array_equal(new, lab):
            break
        lab = new
        for j in range(q):
            idx = lab == j
            if idx.any():
                C[j] = X[idx].mean(axis=0)
    return lab


def _binary_partition(X: np.ndarray, q: int) -> List[List[int]]:
    """Рекурсивное бинарное деление на ``<= q`` групп по лучшей оси (SSE-критерий)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    def sse(idx: np.ndarray) -> float:
        if idx.size <= 1:
            return 0.0
        Y = X[idx]
        return float(((Y - Y.mean(axis=0)) ** 2).sum())

    groups = [np.arange(X.shape[0])]
    while len(groups) < q:
        best = None
        for gi, g in enumerate(groups):
            if g.size < 2:
                continue
            for c in range(X.shape[1]):
                vals = X[g, c]
                thr = float(np.median(vals))
                left, right = g[vals <= thr], g[vals > thr]
                if left.size == 0 or right.size == 0:
                    continue
                score = sse(left) + sse(right)
                if best is None or score < best[0]:
                    best = (score, gi, left, right)
        if best is None:
            break
        _, gi, left, right = best
        groups = groups[:gi] + [left, right] + groups[gi + 1:]
    return [g.tolist() for g in groups]


def _candidate_partitions(D: np.ndarray, q: int, seed: int = 0, n_separators: int = 1,
                          arity_grid=None):
    """Кандидатные разбиения индексов ``0..m-1`` на ``<= k`` групп (выбор лучшего по стоимости).

    (a) 1-D MDS + k-средние для ``k`` из ``arity_grid`` (по умолчанию ``{2, 3, q}``) — важно
    пробовать **малые** ``k``: при ``q ≫ фактического ветвления`` сплит на ``q`` групп кластеризует
    «по значениям расстояний», а не по ветвям дерева, и выигрыша не даёт;
    (b)/(c) при ``n_separators >= 3`` — k-D MDS + k-means++ и рекурсивные бинарные деления.
    """
    m = D.shape[0]
    out = []
    X1 = _mds(D, 1)
    ks = sorted({k for k in (arity_grid or (2, 3, q)) if 2 <= k <= min(int(q), m)})
    for k in ks:
        lab = _qmeans1d(X1, k)
        out.append([[t for t in range(m) if lab[t] == c] for c in range(k)])
    if n_separators >= 3:
        d = max(1, min(3, m - 1))
        Xk = _mds(D, d) if d > 1 else X1
        if Xk.shape[1] > 1:
            lab2 = _qmeans_nd(Xk, q, seed=seed)
            out.append([[t for t in range(m) if lab2[t] == c] for c in range(q)])
            out.append(_binary_partition(Xk, q))
        else:
            out.append(_binary_partition(X1.reshape(-1, 1), q))
    return out


def grow_tree(m: int, Dstar: np.ndarray, q: int = 2, lam: float = 0.01,
              max_nodes: int = None, seed: int = 0,
              val_frac: float = 0.0, val_tol: float = 0.0,
              val_pairs=None, leaf_ell: float = 0.0, lam_ell: float = 0.0,
              n_separators: int = 1, arity_grid=None,
              beam_leaves: int = 0) -> Tuple[PadicTree, dict]:
    """Вырастить q-арное дерево жадным разбиением листьев по остатку + MDL.

    Стоимость: ``Σ_{(i,j)∈train}(d_p(i,j) − D*_ij)² + λ·n_nodes``. Сплит принимается, если он
    **улучшает train-остаток** и (при заданном hold-out) **не ухудшает val-остаток** более чем
    на ``val_tol``. Это делает ``λ`` проверяемым: решение об остановке подтверждает валидация,
    а не только штраф за узлы.

    ``leaf_ell``: ``0.0`` (по умолчанию) — жёсткая модель «items в листе = одна точка»;
    ``None`` — **пер-листовой** «мягкий остаток» (лист как точка типа **III**), подбирается по
    train в **замкнутой форме** (``x* = mean(D*)·q^{depth}``, обрезка в ``(q^{-1},1]``);
    число — фиксировать глобально. ``lam_ell`` — MDL-штраф за каждый лист с ненулевым остатком
    (лишние параметры не бесплатны).

    Hold-out задаётся ``val_frac > 0`` (случайная доля пар, ``seed``) или ``val_pairs`` (явные
    пары). При ``val_frac == 0`` и ``val_pairs is None`` поведение (и числа) прежние — все пары
    идут в train, ``info["cost_history_val"]`` пуст.

    ``info``: ``item_leaf[i]`` — лист-узел item ``i``; ``cost_history`` — train-стоимость (с ``λ``)
    после каждого принятого сплита; ``cost_history_val`` — val-остаток; ``gains``; ``n_nodes``.
    """
    Dstar = np.asarray(Dstar, dtype=float)
    if Dstar.shape != (m, m):
        raise ValueError(f"Dstar должен быть ({m},{m})")
    if max_nodes is None:
        max_nodes = 2 * m + 2

    tri = np.triu_indices(m, 1)
    all_pairs = np.stack(tri, axis=1)
    if val_pairs is not None:
        val = np.asarray(val_pairs, dtype=int).reshape(-1, 2)
        used = {(int(a), int(b)) for a, b in val}
        trn = np.array([[int(a), int(b)] for a, b in all_pairs
                        if (int(a), int(b)) not in used], dtype=int)
    elif val_frac and float(val_frac) > 0.0:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(all_pairs.shape[0])
        n_val = int(round(float(val_frac) * all_pairs.shape[0]))
        val = all_pairs[perm[:n_val]]
        trn = all_pairs[perm[n_val:]]
    else:
        val, trn = None, all_pairs

    node_sets: List[set] = [set(range(m))]
    parent: List[int] = [-1]
    cost_history: List[float] = []
    val_history: List[float] = []
    ell_g = 0.0 if leaf_ell is None else float(leaf_ell)
    fit_leaf = leaf_ell is None                   # None => пер-листовой «мягкий остаток» (тип III)
    ell_of: dict = {}                             # {узел-лист: ell}

    def _res(pairs, sets, par, e_of) -> float:
        if pairs.shape[0] == 0:
            return 0.0
        D = _dp_from_nodes(sets, par, m, q, ell_g, e_of)
        ii, jj = pairs[:, 0], pairs[:, 1]
        return float(((D[ii, jj] - Dstar[ii, jj]) ** 2).sum())

    def residual(pairs, sets, par) -> float:
        return _res(pairs, sets, par, ell_of)

    def fit_leaf_ells(sets, par, subset=None, base=None) -> dict:
        """Пер-листовой «мягкий остаток» по train-парам — **замкнутая форма**.

        Для листа ``v`` глубины ``d`` минимизируется ``Σ(c·x − D*)²`` при ``c = q^{-d}``
        (одна переменная ``x = q^{-ell}`` на лист) ⇒ ``x* = mean(D*) / c``; обрезка в ``(q^{-1}, 1]``;
        ``ell = −log_q(x*) ∈ [0, 1)``. Пары — из **train** (val не участвует).
        Остаток принимается только если он **окупает** MDL-штраф (``sst − sse > lam_ell``).

        ``subset`` — фитить только эти узлы (для пробного сплита: лишь новые дети);
        ``base`` — стартовый словарь остатков (инкрементально).
        """
        out = {} if base is None else dict(base)
        if not fit_leaf or trn.shape[0] == 0:
            return out
        depth, is_leaf = _depths_and_leaves(sets, par)
        leaf_id = _leaf_of_item(sets, is_leaf, m)
        ii, jj = trn[:, 0], trn[:, 1]
        same = leaf_id[ii] == leaf_id[jj]
        for v in (range(len(sets)) if subset is None else subset):
            if not is_leaf[v]:
                out.pop(int(v), None)
                continue
            sel = same & (leaf_id[ii] == v)
            if not bool(sel.any()):
                out.pop(int(v), None)
                continue
            dv = Dstar[ii[sel], jj[sel]]
            c = float(q) ** (-depth[v])                      # D = c·x для пар внутри листа
            x = min(1.0, max(1.0 / float(q) + 1e-12, float(dv.mean()) * float(q) ** depth[v]))
            sse = float(((c * x - dv) ** 2).sum())
            sst = float((dv ** 2).sum())                     # жёсткая модель: D = 0 внутри листа
            e = -float(np.log(x)) / float(np.log(q))
            if e > 1e-6 and (sst - sse) > lam_ell:           # MDL: остаток должен окупаться
                out[int(v)] = e
            else:
                out.pop(int(v), None)
        return out

    def cost_train(sets, par, e_of) -> float:
        return _res(trn, sets, par, e_of) + lam * len(sets) + lam_ell * len(e_of)

    def cost_val(sets, par, e_of) -> float:
        return 0.0 if val is None else _res(val, sets, par, e_of)

    def record() -> None:
        cost_history.append(cost_train(node_sets, parent, ell_of))
        if val is not None:
            val_history.append(cost_val(node_sets, parent, ell_of))

    ell_of = fit_leaf_ells(node_sets, parent)
    record()
    gains: List[float] = []
    while len(node_sets) < max_nodes:
        nv = len(node_sets)
        leaves = [v for v in range(nv) if not any(parent[u] == v for u in range(nv))]
        if beam_leaves and len(leaves) > beam_leaves:
            leaves = sorted(leaves, key=lambda v: -len(node_sets[v]))[:beam_leaves]
        base = cost_train(node_sets, parent, ell_of)
        base_val = cost_val(node_sets, parent, ell_of)
        best = None                              # (gain, v, groups)
        for v in leaves:
            S = sorted(node_sets[v])
            if len(S) < 2:
                continue
            for part in _candidate_partitions(Dstar[np.ix_(S, S)], q, seed=seed + v,
                                              n_separators=n_separators,
                                              arity_grid=arity_grid):
                parts = [p for p in part if p]
                if len(parts) < 2:
                    continue
                groups = [set(S[t] for t in p) for p in parts]
                trial_sets = node_sets + groups
                trial_parent = parent + [v] * len(groups)
                # пробное дерево оцениваем с ЕГО собственным остатком (только новые листья)
                ell_t = fit_leaf_ells(trial_sets, trial_parent,
                                      subset=range(len(node_sets), len(trial_sets)), base=ell_of)
                ell_t.pop(int(v), None)                  # сплитуемый лист больше не лист
                gain = base - cost_train(trial_sets, trial_parent, ell_t)
                if gain <= 1e-12:
                    continue
                if val is not None and cost_val(trial_sets, trial_parent, ell_t) > base_val + val_tol:
                    continue                          # hold-out не подтверждает сплит
                if best is None or gain > best[0]:
                    best = (gain, v, groups, ell_t)
        if best is None:
            break
        gain, v, groups, ell_of = best
        node_sets = node_sets + groups
        parent = parent + [v] * len(groups)
        gains.append(gain)
        record()

    item_leaf = {}
    for v, s in enumerate(node_sets):
        is_leaf = not any(parent[u] == v for u in range(len(node_sets)))
        if is_leaf:
            for i in s:
                item_leaf[i] = v
    ids = tuple(str(k) for k in range(len(node_sets)))
    labels = {str(k): tuple(str(i) for i in sorted(node_sets[k])) for k in range(len(node_sets))}
    tree = PadicTree(q=int(q), ids=ids, parent=tuple(parent), labels=labels)
    info = {"item_leaf": item_leaf, "cost_history": cost_history,
            "cost_history_val": val_history, "gains": gains, "n_nodes": tree.n_nodes,
            "leaf_ell": (float(np.mean(list(ell_of.values()))) if ell_of else ell_g),
            "n_ell": len(ell_of),
            "D_hat": _dp_from_nodes(node_sets, parent, m, q, ell_g, ell_of),
            "n_separators": int(n_separators), "beam_leaves": int(beam_leaves)}
    return tree, info


def growth_cost(tree: PadicTree, item_leaf: dict, Dstar: np.ndarray, lam: float = 0.01) -> float:
    """Стоимость выращенного дерева: Σ(d_p(item_i,item_j) − D*_ij)^2 + λ·n_nodes."""
    m = Dstar.shape[0]
    D = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            D[i, j] = D[j, i] = tree.d_p(item_leaf[i], item_leaf[j])
    return float(((D - Dstar) ** 2).sum() / 2.0) + lam * tree.n_nodes
