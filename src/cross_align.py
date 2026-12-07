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

__all__ = ["share_key", "align_diffs", "ru_offset_map", "align_by_ili"]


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


def ru_offset_map(ru_tab: str, pos: str = "n") -> Dict[str, str]:
    """ILI-провайдер (D4b): ``{ru_лемма_нижним_регистром -> en_offset}`` из ``omw-ru.tab``.

    Таблица OMW даёт ``offset-n -> [rus-леммы]``; разворачиваем в обратное отображение, чтобы
    по RU-дифференции найти её EN-offset (общий смысл).
    """
    from src.omw import parse_tab_file
    out: Dict[str, str] = {}
    for sid, lems in parse_tab_file(ru_tab, "rus", pos=pos).items():
        off = sid.rsplit("-", 1)[0]
        for lem in lems:
            out.setdefault(str(lem).strip().lower(), off)
    return out


def align_by_ili(diffs_ru, ru_tab: str, en_ontology, pos: str = "n") -> dict:
    """D4b: согласовать RU-дифференции с EN-узлами по общему EN-offset (ILI), не по строке.

    RU-дифференция (лемма) → EN-offset через ``omw-ru.tab``; EN-онтология даёт ``offset -> леммы``.
    Так «мужской»(ru) находит EN-offset и его EN-леммы (`male`, …) — общий смысл. Возвращает связь
    ``{ru_дифференция -> (offset, [EN-леммы])}`` и покрытие.
    """
    ru_to_off = ru_offset_map(ru_tab, pos)
    # offset -> EN-леммы (по EN-онтологии: id 'n:00004475' -> леммы)
    off_to_en: Dict[str, List[str]] = {}
    for nid in en_ontology.node_ids:
        if ":" not in nid:
            continue
        off = nid.split(":", 1)[1]
        off_to_en.setdefault(off, []).extend(str(l).lower() for l in en_ontology.labels.get(nid, ()))
    fb = {w for ws in diffs_ru.values() for w in ws}
    linked: Dict[str, tuple] = {}
    for w in fb:
        off = ru_to_off.get(w)
        if off and off in off_to_en:
            linked[w] = (off, sorted(set(off_to_en[off])))
    return {"n_ru": len(fb), "n_linked": len(linked),
            "link_frac": (len(linked) / max(1, len(fb))),
            "sample": {k: v for k, v in list(linked.items())[:5]}}

