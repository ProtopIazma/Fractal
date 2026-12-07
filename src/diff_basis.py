# ==============================================================================
# ФАЙЛ: diff_basis.py
# НАЗНАЧЕНИЕ: Базис дифференций Δ (обратимая взаимовычислимость: v=u+Δ, v−Δ=u).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — docs/SPEC_VECTORS.md.
# ==============================================================================
"""Базис дифференций Δ: слова (векторы) взаимовычислимы внутри языка и между языками.

Требование (см. обсуждение этапа): для ISA-ребра ``u → v`` есть ТОЧНАЯ обратимая операция

    v = u + Δ(u→v)        Δ(u→v) = Σ выбранных дифференций
    u = v − Δ(u→v)        (обратная операция)

Этот модуль — **Фаза D0 (диагностика)**: из готовых векторов концептов считает дифференцию
каждого ребра ``δ = v − u`` и проверяет **разложимость** на базис признаков (``own(v)`` — новые
признаки относительно родителя). Даёт честные числа: доля обратимых рёбер и размер базиса Δ.

Дальше (D1/D2): разложение из глоссов (C) + дообучение на обратимость (A) со снапом в ``Z_q``.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from src.fractal_vector import FractalVector

__all__ = ["edge_delta", "reversibility_report", "own_features", "decompose_report"]


def edge_delta(cf, parent: str, child: str) -> FractalVector:
    """Дифференция ребра ``δ = v_child − v_parent`` (точно, в ``Z_q^D``)."""
    return cf.vector(child) - cf.vector(parent)


def reversibility_report(cf, edges) -> dict:
    """Диагностика разложимости рёбер: ``v = u + δ``, ``δ = Σ own(child)``, ``v − δ = u``.

    ``edges`` — итерируемое ``(parent_concept, child_concept)`` (обычно ISA-рёбра внутри языка).
    Дифференция ребра собирается из **дифференций-признаков** ``own(child)`` (новые признаки
    относительно родителя); проверяется точное равенство ``v == u + Σδ_w`` и обратимость.
    """
    edges = list(edges)
    total = len(edges)
    ok_exact = 0
    sizes: List[int] = []
    for parent, child in edges:
        u = cf.vector(parent)
        v = cf.vector(child)
        own = [w for w in cf.features(child) if w not in set(cf.features(parent))]
        sizes.append(len(own))
        delta = cf.basis.vector(own)
        if u + delta == v:                       # точно в Z_q^D
            ok_exact += 1
    # доля собственных признаков от всех признаков ребёнка (насколько «= родитель + новое»)
    return {"edges": total,
            "exact_frac": (ok_exact / total) if total else float("nan"),
            "own_mean": float(np.mean(sizes)) if sizes else float("nan"),
            "own_max": int(max(sizes)) if sizes else 0}


def own_features(cf, parent: str, child: str) -> List[str]:
    """Собственные дифференции ребра: ``F(child) \\ F(parent)`` (D1/(C): «что глосс добавил»)."""
    return sorted(w for w in cf.features(child) if w not in set(cf.features(parent)))


def decompose_report(cf, edges) -> dict:
    """D1: разложение узлов на дифференции (C): доля «чистого наследования» и базис Δ.

    Для каждого ребра ``u→v``: ``own = F(v) \\ F(u)``; проверяем ``v == u + Σ own`` и
    считаем долю признаков ребёнка, «объяснённых» родителем (``|F(v) ∩ F(u)| / |F(v)|``).
    Возвращает размер базиса Δ (число РАЗЛИЧНЫХ дифференций-генераторов) и метрики.
    """
    edges = list(edges)
    gens: set = set()
    inherit: List[float] = []
    exact = 0
    for parent, child in edges:
        fp, fc = set(cf.features(parent)), set(cf.features(child))
        own = fc - fp
        gens |= own
        inherit.append(len(fp & fc) / len(fc) if fc else 1.0)
        if cf.vector(parent) + cf.basis.vector(sorted(own)) == cf.vector(child):
            exact += 1
    n = len(edges)
    return {"edges": n, "delta_basis": len(gens),
            "exact_frac": (exact / n) if n else float("nan"),
            "inherit_mean": float(np.mean(inherit)) if inherit else float("nan")}
