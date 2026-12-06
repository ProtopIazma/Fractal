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


def assign_roles(tokens: List[str], wv, adj_pos: str = "pre") -> Dict[str, str]:
    """Токены → ``{pred, agent, patient}`` (по типам; неизвестные слова игнорируются).

    **Модификаторы**: ``property``-слова прикрепляются к сущности-голове по порядку слов:
    ``adj_pos="pre"`` (EN: прил. перед сущ.) — к **следующей** сущности; ``adj_pos="post"``
    (RU: прил. после сущ.) — к **предыдущей**. Значение слота = ``[мод., … , голова]``.
    """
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
    props = [(i, t) for i, t in enumerate(toks) if wv.has(t) and _type(wv, t) == "property"]

    attach: Dict[int, List[str]] = {}
    for pi, pt in props:                              # свойство -> голове (по порядку слов)
        before = [e for e in ents if e[0] < pi]
        after = [e for e in ents if e[0] > pi]
        if adj_pos == "post":                          # RU: прил. после сущ. -> предшествующая
            target = before[-1] if before else (after[0] if after else None)
        else:                                          # EN: прил. перед сущ. -> следующая
            target = after[0] if after else (before[-1] if before else None)
        if target:
            attach.setdefault(target[0], []).append(pt)

    def val(idx: int, t: str):
        mods = attach.get(idx, [])
        return (mods + [t]) if mods else t

    if pred is not None:
        before = [e for e in ents if e[0] < pidx]
        after = [e for e in ents if e[0] > pidx]
        agent_t = before[0] if before else None
        patient_t = after[0] if after else (before[1] if len(before) > 1 else None)
        agent = val(agent_t[0], agent_t[1]) if agent_t else None
        patient = val(patient_t[0], patient_t[1]) if patient_t else None
    else:
        agent = val(ents[0][0], ents[0][1]) if ents else known[0]
        patient = val(ents[1][0], ents[1][1]) if len(ents) > 1 else None

    slots: Dict[str, object] = {"pred": pred, "agent": agent, "patient": patient}
    return {k: v for k, v in slots.items() if v is not None}
