# ==============================================================================
# ФАЙЛ: stage4_eval.py
# НАЗНАЧЕНИЕ: Харнесс K3: link-prediction (MRR/Hits), граф-дистанции, Spearman, bootstrap.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — харнесс оценки (контракт K3).

Метрики over **пространство индексов узлов** (0..n-1), расстояние задаётся функцией
``dist_fn(i, j) -> float`` (меньше = ближе). Это позволяет оценивать и baselines
(эмбеддинги), и будущий p-адический объект одной и той же процедурой.

  * ``depths`` / ``nodes_by_depth`` — глубина в лесу (рёбра ребёнок->родитель);
  * ``graph_dist_matrix`` — кратчайшие пути (scipy.sparse.csgraph), BFS без весов;
  * ``rank_of_true`` / ``mrr`` / ``hits_at_k`` / ``link_prediction`` — K1 (held-out ребро:
    истинный родитель должен быть ближе всех среди кандидатов);
  * ``sample_pairs`` / ``spearman_dp_graph`` — K2 (Spearman между d_p и граф-дистанцией);
 * ``spearman`` / ``bootstrap_ci`` — статистика (перенесена из удалённого semantic_eval);
  * ``parent_level_candidates`` — кандидаты-родители (уровень ``depth-1``);
  * ``euclid_dist_fn`` — адаптер для эмбеддингов (Euclid).

Ключевая деталь (ультраметрика): ``d_p = q^(-depth(LCA))`` даёт **уровень**, а не
направление, поэтому сиблинги равноудалены от ребёнка. Ограничив кандидатов уровнем
``depth(child)-1`` (``parent_level_candidates``), сиблинги исключаются и истинный
родитель становится единственно ближайшим — корректный тест для p-адики.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

__all__ = [
    "dist_fn_type",
    "depths",
    "nodes_by_depth",
    "graph_dist_matrix",
    "parent_level_candidates",
    "rank_of_true",
    "mrr",
    "hits_at_k",
    "link_prediction",
    "sample_pairs",
    "spearman",
    "bootstrap_ci",
    "spearman_dist_graph",
    "spearman_dp_graph",
    "euclid_dist_fn",
]

dist_fn_type = Callable[[int, int], float]


def depths(n: int, edges: Iterable[Tuple[int, int]]) -> Tuple[List[int], List[int]]:
    """Глубины узлов (корни = 0) и массив родителей из рёбер ребёнок->родитель.

    Итеративно (без рекурсии). Рёбра предполагают лес; циклы не поддерживаются.
    """
    parent = [-1] * n
    for c, p in edges:
        c, p = int(c), int(p)
        if 0 <= c < n and 0 <= p < n and c != p:
            parent[c] = p
    depth: List[int] = [0] * n
    done = [False] * n
    for i in range(n):
        if done[i]:
            continue
        chain: List[int] = []
        v = i
        while v != -1 and not done[v]:
            chain.append(v)
            v = parent[v]
        base = -1 if v == -1 else depth[v]
        for k, w in enumerate(reversed(chain)):
            depth[w] = base + 1 + k
            done[w] = True
    return depth, parent


def nodes_by_depth(n: int, edges: Iterable[Tuple[int, int]]) -> Tuple[List[int], Dict[int, List[int]]]:
    depth, _ = depths(n, edges)
    by_depth: Dict[int, List[int]] = {}
    for i in range(n):
        by_depth.setdefault(depth[i], []).append(i)
    return depth, by_depth


def graph_dist_matrix(n: int, edges: Iterable[Tuple[int, int]]) -> np.ndarray:
    """Матрица кратчайших путей (неориентированный граф, рёбра веса 1)."""
    if n == 0:
        return np.zeros((0, 0))
    rows, cols = [], []
    for c, p in edges:
        rows += [int(c), int(p)]
        cols += [int(p), int(c)]
    graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return shortest_path(graph, directed=False, unweighted=True)


def parent_level_candidates(child: int, depth: Sequence[int],
                            by_depth: Dict[int, List[int]]) -> List[int]:
    """Кандидаты-родители ребёнка (все узлы уровня ``depth[child]-1``)."""
    level = int(depth[child]) - 1
    if level < 0:
        return []
    return [c for c in by_depth.get(level, []) if c != child]


def rank_of_true(dist_fn: dist_fn_type, node: int, target: int,
                 candidates: Sequence[int]) -> int:
    """1-базовый ранг ``target`` среди ``candidates`` по возрастанию расстояния до ``node``."""
    order = sorted(candidates, key=lambda c: float(dist_fn(node, c)))
    for r, c in enumerate(order, start=1):
        if c == target:
            return r
    return len(order) + 1


def mrr(ranks: Sequence[int]) -> float:
    return float(np.mean([1.0 / r for r in ranks])) if len(ranks) else 0.0


def hits_at_k(ranks: Sequence[int], k: int) -> float:
    if not len(ranks):
        return 0.0
    return float(np.mean([1.0 if r <= k else 0.0 for r in ranks]))


def link_prediction(dist_fn: dist_fn_type, held_out_edges: Iterable[Tuple[int, int]],
                    candidates_of: Callable[[int], Sequence[int]]) -> np.ndarray:
    """Ранги истинных родителей для held-out рёбер (K1). Возвращает массив 1-базовых рангов."""
    ranks: List[int] = []
    for child, parent in held_out_edges:
        child, parent = int(child), int(parent)
        cand = [c for c in candidates_of(child) if c != child]
        if parent in cand:
            ranks.append(rank_of_true(dist_fn, child, parent, cand))
    return np.asarray(ranks, dtype=int)


def sample_pairs(n: int, m: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.integers(0, n, size=m)
    b = rng.integers(0, n, size=m)
    mask = a != b
    return a[mask], b[mask]


def spearman_dist_graph(dist_fn: dist_fn_type, n: int, graph_dist: np.ndarray,
                        m: int = 2000, seed: int = 0) -> float:
    """K2: Spearman между ``dist_fn`` и граф-дистанцией на случайных парах.

    Для беркович-моделей ``dist_fn`` — это ``d_B`` (метрика обучения); ``d_p`` (метрика
    чтения) подаётся отдельно через ``BerkovichEncoder.dp_fn`` как диагностика.
    """
    a, b = sample_pairs(n, m, seed)
    dp = np.array([float(dist_fn(int(x), int(y))) for x, y in zip(a, b)])
    gd = np.asarray(graph_dist)[a, b]
    return spearman(dp, gd)


# back-compat: старое (менее точное) имя
spearman_dp_graph = spearman_dist_graph


def euclid_dist_fn(embedding: np.ndarray) -> dist_fn_type:
    """Адаптер: евклидово расстояние между строками эмбеддинга."""
    v = np.asarray(embedding, dtype=float).reshape(len(embedding), -1)
    sq = (v ** 2).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (v @ v.T)
    dist = np.sqrt(np.clip(d2, 0.0, None))
    return lambda i, j: float(dist[int(i), int(j)])


# ---- статистика (перенесено из semantic_eval; нужно харнессу Stage 4) ----

def spearman(a, b) -> float:
    """Spearman rank correlation (scipy)."""
    from scipy.stats import spearmanr

    rho = spearmanr(np.asarray(a), np.asarray(b)).correlation
    return float(rho)


def bootstrap_ci(values, statistic=np.mean, n_boot: int = 2000, seed: int = 0,
                 alpha: float = 0.05):
    """Percentile bootstrap CI ``(lo, hi)`` статистики ``statistic`` по ``values``."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    n = len(values)
    stats = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats[k] = statistic(values[idx])
    lo, hi = np.quantile(stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)
