# ==============================================================================
# ФАЙЛ: wsd.py
# НАЗНАЧЕНИЕ: Снятие полисемии (WSD): Lesk по глоссам WordNet.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""WSD — снятие полисемии (word sense disambiguation) базовым алгоритмом Lesk по глоссам.

Классический Lesk: из синсетов слова выбирается тот, чья глосса (определение) максимально
перекрывается с контекстом (плюс вклад самого слова). Работает на данных WordNet (глоссы из
``data.noun``), без внешних корпусов. Это **baseline**: настоящая WSD требует контекстного корпуса
(SemCor) и обучаемого контекстного энкодера — здесь проверяется только «словарная» часть.
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

__all__ = ["lesk", "context_words"]

_TOKEN = re.compile(r"[0-9a-zA-Zа-яА-ЯёЁ]+")


def context_words(text) -> set:
    """Множество слов текста (нижний регистр, только буквы/цифры)."""
    return set(_TOKEN.findall(str(text).lower()))


def lesk(word: str, context: str, senses: Sequence[Tuple[str, str]]) -> Tuple[str, int]:
    """Синсет слова по Lesk: ``senses = [(sense_id, gloss), ...]``.

    Счёт = ``|контекст ∩ глосса| + |слово ∩ глосса|``; tie -> первый по порядку.
    Возвращает ``(sense_id, score)``.
    """
    cw = context_words(context)
    ww = context_words(word)
    best_id, best_score = "", -1
    for sid, gloss in senses:
        gw = context_words(gloss)
        score = len(cw & gw) + len(ww & gw)
        if score > best_score:
            best_id, best_score = sid, score
    return best_id, best_score


def lesk_senses(word: str, context: str, ontology) -> Tuple[str, int]:
    """Lesk по онтологии: синсеты берутся как узлы, чьи леммы содержат ``word``; глоссы — ``ontology.glosses``."""
    w = str(word).strip().lower()
    senses: List[Tuple[str, str]] = []
    for nid in ontology.node_ids:
        if any(w == str(l).lower() for l in ontology.labels.get(nid, ())):
            senses.append((nid, ontology.glosses.get(nid, "")))
    if not senses:
        return "", 0
    return lesk(word, context, senses)
