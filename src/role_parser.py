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

__all__ = ["assign_roles", "EN_CUES", "RU_CUES"]

# предлог-маркер -> роль (для назначения доп. ролей из поверхностной формы)
EN_CUES = {"to": "recipient", "with": "instrument", "by": "instrument",
           "in": "location", "at": "location", "on": "location", "into": "location"}
RU_CUES = {"к": "recipient", "ко": "recipient", "с": "instrument", "со": "instrument",
           "в": "location", "во": "location", "на": "location"}


def _type(wv, word: str) -> Optional[str]:
    ts = wv.types(word)
    return ts[0] if ts else None


def assign_roles(tokens: List[str], wv, adj_pos: str = "pre", cues: Dict[str, str] = None) -> Dict[str, str]:
    """Токены → ``{pred, agent, patient, recipient, instrument, location, …}`` (по типам).

    **Модификаторы**: ``property``-слова крепятся к сущности-голове по порядку слов (``adj_pos``:
    ``pre`` — к следующей, ``post`` — к предыдущей); значение слота = ``[мод., … , голова]``.
    **Доп. роли**: если перед сущностью стоит предлог-маркер из ``cues`` (``{предлог: роль}``),
    сущность получает эту роль (``recipient``/``instrument``/``location``).
    """
    toks = [str(t).strip().lower() for t in tokens if str(t).strip()]
    known = [t for t in toks if wv.has(t)]
    if not known:
        return {}
    cues = {str(k).lower(): v for k, v in (cues or {}).items()}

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

    ent_role: Dict[int, str] = {}                     # роль по предлогу-маркеру
    for i, t in ents:
        cue = toks[i - 1] if i - 1 >= 0 else None
        r = cues.get(cue) if cue else None
        if r:
            ent_role[i] = r

    slots: Dict[str, object] = {}
    if pred is not None:
        slots["pred"] = pred
    for i, t in ents:                                  # явные роли (recipient/instrument/location)
        r = ent_role.get(i)
        if r and r not in slots:
            slots[r] = val(i, t)

    rem = [(i, t) for (i, t) in ents if i not in ent_role]
    if pred is None:
        before, after = rem, []
    else:
        before = [e for e in rem if e[0] < pidx]
        after = [e for e in rem if e[0] > pidx]
    if "agent" not in slots and before:
        slots["agent"] = val(before[0][0], before[0][1])
    if "patient" not in slots and after:
        slots["patient"] = val(after[0][0], after[0][1])
    if "patient" not in slots and len(before) > 1:
        slots["patient"] = val(before[1][0], before[1][1])

    return {k: v for k, v in slots.items() if v is not None}
