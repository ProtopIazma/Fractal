# ==============================================================================
# ФАЙЛ: cross_align.py
# НАЗНАЧЕНИЕ: D4 — согласование дифференций EN↔RU по ILI (общий генератор на смысл).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §3, docs/SPEC_VECTORS.md.
# ==============================================================================
"""D4: межъязыковое согласование дифференций по ILI (единый генератор на смысл).

Идея. Разложение (D1) даёт дифференции-«слова» — на EN (`male`, `adult`, …) и на RU
(`мужской`, `взрослый`, …). Одинаковый смысл должен дать **один общий генератор**. Мост —
межъязыковые соответствия одного слова: если лемма `A` языка EN и лемма `B` языка RU
совпадают на каком-то **ILI-ключе** (общий синглтон-смысл), их генераторы объединяются.

Здесь — «живой» ключ: пересечение по **общей лемме** (co-location лемм в двух онтологиях),
которое можно усилить до настоящего ILI (offset OMW) провайдером.
"""
from __future__ import annotations

from typing import Dict, Iterable, List

__all__ = ["share_key", "align_diffs"]


def share_key(ont_a, ont_b, ids_a: Iterable[str], ids_b: Iterable[str]) -> Dict[str, str]:
    """Мост по общей лемме: ``лемма_нижним_регистром -> канонический генератор``.

    Одна и та же поверхностная лемма (или латинская лемма, разделяемая языками) = один смысл —
    минимальный «живой» ILI-ключ без внешних offset'ов. Для настоящего ILI — провайдер
    (OMW/RU-OMW) даёт пары ``(offset_a, offset_b)``; здесь ключ = сама лемма.
    """
    seen: Dict[str, str] = {}
    for onto, ids in ((ont_a, ids_a), (ont_b, ids_b)):
        for nid in ids:
            for lem in onto.labels.get(nid, ()):
                w = str(lem).strip().lower()
                if w and w not in seen:
                    seen[w] = w                       # каноническое имя генератора = сама лемма
    return seen


def align_diffs(diffs_a: Dict[str, List[str]], diffs_b: Dict[str, List[str]],
                ont_a, ont_b, threshold: float = 0.2) -> dict:
    """D4: объединить дифференции EN↔RU по общим леммам; вернуть ``{генератор: {en, ru}}``.

    ``diffs_a``/``diffs_b`` — ``{концепт: [own-дифференции]}`` по языкам (из D1).
    Дифференции, чьи леммы совпадают между языками, становятся ОБЩИМ генератором.
    Возвращает таблицу генераторов (кто в какой группе) и статистику согласования.
    """
    keys = share_key(ont_a, ont_b, diffs_a.keys(), diffs_b.keys())
    # какие own-признаки встречаются у каждого языка
    fa = {w for ws in diffs_a.values() for w in ws}
    fb = {w for ws in diffs_b.values() for w in ws}
    shared = sorted((fa & fb))                        # буквальное совпадение леммы (напр. латиница)
    en_only = sorted(fa - fb)
    ru_only = sorted(fb - fa)
    return {"shared": shared, "en_only": en_only, "ru_only": ru_only,
            "n_shared": len(shared), "n_en": len(fa), "n_ru": len(fb),
            "shared_frac": (len(shared) / max(1, len(fa | fb)))}
