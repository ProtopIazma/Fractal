# ==============================================================================
# ФАЙЛ: role_dag.py
# НАЗНАЧЕНИЕ: Ролевое ЧАСТИЧНОЕ упорядочение (DAG) для валентности: широкие роли покрывают узкие.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §7, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Роли как **частичный порядок** (DAG), а не строгое дерево.

MERU-идея (конусы): обобщённая роль «содержит» конкретные. ``RoleDAG.distance`` даёт:
``0`` — совпали; ``0.5`` — одна предок другой (совместимы по частичному порядку);
``1`` — несвязанные. ``role_set_distance`` сравнивает наборы ролей (валентность) двух фраз.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

__all__ = ["RoleDAG", "role_set_distance", "DEFAULT_PARENTS"]

# DAG ролей: значение = родитель (широкая роль) или None (вершина)
DEFAULT_PARENTS: Dict[str, Optional[str]] = {
    "arg": None, "adj": None,
    "agent": "arg", "patient": "arg", "recipient": "arg",
    "instrument": "adj", "location": "adj",
}


class RoleDAG:
    """Частичный порядок ролей ``{роль: родитель}``."""

    def __init__(self, parents: Dict[str, Optional[str]] = None):
        self.parents = dict(parents if parents is not None else DEFAULT_PARENTS)

    def ancestors(self, role: str):
        out, r = [], role
        while r is not None:
            out.append(r)
            r = self.parents.get(r)
        return out

    def is_ancestor(self, a: str, b: str) -> bool:
        return a in self.ancestors(b)

    def distance(self, a: str, b: str) -> float:
        if a == b:
            return 0.0
        if self.is_ancestor(a, b) or self.is_ancestor(b, a):
            return 0.5                       # совместимы (одна покрывает другую)
        return 1.0                            # несвязанные роли


def role_set_distance(roles_a: Iterable[str], roles_b: Iterable[str],
                      dag: RoleDAG = None) -> float:
    """Расстояние наборов ролей (валентность): максимум по несопоставленным ролям.

    Роль из одного набора ищет ближайшую (по ``RoleDAG``) в другом; ``max`` сохраняет
    ультраметричность строки ``[0, 0.5, 1]``.
    """
    dag = dag or RoleDAG()
    a, b = set(roles_a), set(roles_b)
    if not a and not b:
        return 0.0
    cost = 0.0
    for r in a - b:
        cost = max(cost, min((dag.distance(r, s) for s in b), default=1.0))
    for r in b - a:
        cost = max(cost, min((dag.distance(r, s) for s in a), default=1.0))
    return cost
