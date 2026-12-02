# ==============================================================================
# ФАЙЛ: tree_ops.py
# НАЗНАЧЕНИЕ: Операции над лесом родителей без онтологии (DAG->лес: single_parent).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Операции над множеством родителей (только stdlib), вынесенные из ``ontology_io``,
чтобы модули-геометрии (``padic_object``) не тянули загрузчики онтологии и ``data/``
(нужно воркер-профилю: см. ``src/runner.py``, ``docs/PARALLEL.md``).
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

__all__ = ["single_parent"]


def single_parent(parents: Dict[str, Iterable[str]]) -> Dict[str, Optional[str]]:
    """Выбрать одного родителя на узел (DAG → лес), без циклов (union-find).

    Правило (**детерминированное соглашение**): дети обходятся в лексикографическом порядке,
    у каждого берётся **первый по алфавиту родитель, не замыкающий цикл** (проверка union-find).

    ВНИМАНИЕ: это соглашение, а не принцип — остальные гиперонимы (multi-parent рёбра DAG)
    **отбрасываются** (цена редукции печатается DAG-скриптом).

    Возвращает ``{child: parent | None}`` (``None`` = корень).
    """
    parent_of: Dict[str, Optional[str]] = {c: None for c in parents}
    comp: Dict[str, str] = {c: c for c in parents}

    def find(x: str) -> str:
        while comp[x] != x:
            comp[x] = comp[comp[x]]
            x = comp[x]
        return x

    for child in sorted(parents):
        for p in sorted(parents.get(child, ())):
            if p == child:
                continue
            a, b = find(child), find(p)
            if a != b:
                comp[a] = b
                parent_of[child] = p
                break
    return parent_of
