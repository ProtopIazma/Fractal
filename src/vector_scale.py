# ==============================================================================
# ФАЙЛ: vector_scale.py
# НАЗНАЧЕНИЕ: Масштабные агрегаты векторного слоя (распределения d_p, recall@1).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — docs/SPEC_VECTORS.md.
# ==============================================================================
"""Масштабные агрегаты векторного слоя: распределения ``d_p`` и точность памяти.

Функции принимают уже собранные ``ConceptFeatures``/``FractalMemory`` и онтологию —
поэтому одинаково работают на синтетике (тесты) и на полном WordNet/RuWordNet (скрипт).
"""
from __future__ import annotations

from statistics import mean, median
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

__all__ = ["stats", "distinct_stats", "vector_collisions", "hypernym_stats",
           "cross_type_stats", "recall_at1", "memory_stats"]


def stats(xs: Iterable[float]) -> Dict[str, float]:
    """n / mean / median / min / max / доля строго положительных."""
    xs = [float(x) for x in xs]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": float(mean(xs)), "median": float(median(xs)),
            "min": min(xs), "max": max(xs),
            "frac_pos": sum(1 for x in xs if x > 0.0) / len(xs)}


def distinct_stats(pairs) -> Dict[str, float]:
    """Статистика по парам ``(v_q, dim)``: доля различных + распределение оценки ``v_q``.

    ВАЖНО: различие считаем через ``v_q`` (индекс первого различающегося разряда), а НЕ через
    float ``q**(-v_q)`` — при больших ``v_q`` последнее **уходит в 0** (underflow float64).
    Это исправляет ложное «гиперонимы почти не разделяются».
    """
    pairs = list(pairs)
    n = len(pairs)
    if n == 0:
        return {"n": 0}
    vq = [int(j) for j, dim in pairs if j < dim]
    return {"n": n, "frac_distinct": len(vq) / n,
            "vq_mean": float(mean(vq)) if vq else float("nan"),
            "vq_median": float(median(vq)) if vq else float("nan"),
            "vq_max": int(max(vq)) if vq else -1}


def hypernym_stats(cf, ontology, ids: Sequence[str]) -> Dict[str, float]:
    """Статистика ``v_q(child, parent)`` по рёбрам, оба конца которых в ``ids``."""
    s = set(ids)
    pairs = []
    for c in ids:
        vc = cf.vector(c)
        for p in ontology.parents.get(c, ()):
            if p in s and p != c:
                pairs.append((vc.vq(cf.vector(p)), vc.dim))
    return distinct_stats(pairs)


def cross_type_stats(cf, ontology, ids: Sequence[str], type_of, n: int = 2000,
                     seed: int = 0) -> Dict[str, float]:
    """Статистика ``v_q`` на случайных парах **разных типов** (все должны быть различимы)."""
    rng = np.random.default_rng(seed)
    ids = list(ids)
    pairs = []
    guard = 0
    while len(pairs) < n and guard < n * 50 and ids:
        guard += 1
        a, b = ids[int(rng.integers(0, len(ids)))], ids[int(rng.integers(0, len(ids)))]
        if a != b and type_of(a) != type_of(b):
            va = cf.vector(a)
            pairs.append((va.vq(cf.vector(b)), va.dim))
    return distinct_stats(pairs)


def vector_collisions(vectors: Iterable) -> Dict[str, float]:
    """Сколько РАЗЛИЧНЫХ векторов среди данных (коллизии = повторяющиеся значения)."""
    vs = list(vectors)
    n = len(vs)
    keys = {tuple(int(x) for x in v.coords) for v in vs}
    return {"n": n, "distinct": len(keys), "collisions": n - len(keys),
            "frac_unique": (len(keys) / n) if n else float("nan")}


def memory_stats(memory, queries: Sequence[Tuple[dict, str]], k: int = 1) -> Dict[str, float]:
    """Точность ``recall@k``: доля запросов, где истинная метка попала в top-``k``."""
    ok = 0
    for slots, label in queries:
        top = memory.recall(slots, k=k)
        if any(l == label for l, _ in top):
            ok += 1
    return {"n": len(queries), f"at{k}": (ok / len(queries)) if queries else float("nan")}


def recall_at1(memory, queries) -> Dict[str, float]:
    """Псевдоним ``memory_stats(k=1)`` (обратная совместимость имени)."""
    return memory_stats(memory, queries, 1)
