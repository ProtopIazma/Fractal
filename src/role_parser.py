# ==============================================================================
# ФАЙЛ: role_parser.py
# НАЗНАЧЕНИЕ: Роли из частей речи (type-driven): токены -> {pred, agent, patient}.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — docs/SPEC_VECTORS.md.
# ==============================================================================
"""Грубая ролевая разборка предложения по ЧАСТЯМ РЕЧИ (типам векторного слоя).

Тип слова берётся из ``WordVectors`` (``entity``/``action``/``property``). Правила (SVO,
оффлайн, без внешнего парсера):

  * **действие** (первое слово типа ``action``) — предикат ``pred``;
  * **сущности до** предиката — ``agent`` (первая), остальные — запас для ``patient``;
  * **сущности после** предиката — ``patient`` (первая).

Это «грубая» логическая форма предложения для сборки фразового вектора
(``docs/SPEC_VECTORS.md`` §4); при желании заменяется на полноценный парсер.
"""
from __future__ import annotations

from typing import Dict, List, Optional

__all__ = ["assign_roles"]


def _type(wv, word: str) -> Optional[str]:
    ts = wv.types(word)
    return ts[0] if ts else None


def assign_roles(tokens: List[str], wv) -> Dict[str, str]:
    """Токены → ``{pred, agent, patient}`` (по типам; неизвестные слова игнорируются)."""
    toks = [str(t).strip().lower() for t in tokens if str(t).strip()]
    known = [t for t in toks if wv.has(t)]
    if not known:
        return {}

    pred: Optional[str] = None
    pidx = -1
    for i, t in enumerate(toks):
        if wv.has(t) and _type(wv, t) == "action":
            pred, pidx = t, i
            break

    ents = [(i, t) for i, t in enumerate(toks) if wv.has(t) and _type(wv, t) == "entity"]
    if pred is not None:
        before = [t for i, t in ents if i < pidx]
        after = [t for i, t in ents if i > pidx]
        agent = before[0] if before else None
        patient = after[0] if after else (before[1] if len(before) > 1 else None)
    else:
        agent = ents[0][1] if ents else known[0]
        patient = ents[1][1] if len(ents) > 1 else None

    slots: Dict[str, Optional[str]] = {"pred": pred, "agent": agent, "patient": patient}
    return {k: v for k, v in slots.items() if v is not None}
