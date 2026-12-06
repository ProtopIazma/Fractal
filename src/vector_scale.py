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

__all__ = ["stats", "hypernym_stats", "cross_type_stats", "recall_at1", "memory_stats"]


def stats(xs: Iterable[float]) -> Dict[str, float]:
    """n / mean / median / min / max / доля строго положительных."""
    xs = [float(x) for x in xs]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": float(mean(xs)), "median": float(median(xs)),
            "min": min(xs), "max": max(xs),
            "frac_pos": sum(1 for x in xs if x > 0.0) / len(xs)}


def hypernym_stats(cf, ontology, ids: Sequence[str]) -> Dict[str, float]:
    """Распределение ``d_p(child, parent)`` по рёбрам, оба конца которых в ``ids``."""
    s = set(ids)
    ds = [cf.vector(c).distance(cf.vector(p))
          for c in ids for p in ontology.parents.get(c, ()) if p in s and p != c]
    return stats(ds)


def cross_type_stats(cf, ontology, ids: Sequence[str], type_of, n: int = 2000,
                     seed: int = 0) -> Dict[str, float]:
    """Распределение ``d_p`` на случайных парах **разных типов** (ожидается ≈ 1)."""
    rng = np.random.default_rng(seed)
    ids = list(ids)
    ds: List[float] = []
    guard = 0
    while len(ds) < n and guard < n * 50 and ids:
        guard += 1
        a, b = ids[int(rng.integers(0, len(ids)))], ids[int(rng.integers(0, len(ids)))]
        if a != b and type_of(a) != type_of(b):
            ds.append(cf.vector(a).distance(cf.vector(b)))
    return stats(ds)


def memory_stats(memory, queries: Sequence[Tuple[dict, str]]) -> Dict[str, float]:
    """Точность ``recall@1`` по списку ``(slots, label)``."""
    ok = 0
    for slots, label in queries:
        top = memory.recall(slots, k=1)
        if top and top[0][0] == label:
            ok += 1
    return {"n": len(queries), "at1": (ok / len(queries)) if queries else float("nan")}


def recall_at1(memory, queries) -> Dict[str, float]:
    """Псевдоним ``memory_stats`` (обратная совместимость имени)."""
    return memory_stats(memory, queries)
