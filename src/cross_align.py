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

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

__all__ = ["share_key", "align_diffs", "ru_offset_map", "align_by_ili",
           "en_word_offsets", "anchor_pairs", "compose_en_from_ru",
           "cross_lingual_report", "AnchorResult"]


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
        if ":" in nid:
            pfx, off = nid.split(":", 1)
            if pos is not None and pfx != pos:
                continue
        else:
            off = nid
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


def en_word_offsets(en_ontology, pos: str = None) -> Dict[str, str]:
    """D5: ``{EN-лемма_нижним_регистром -> offset}`` из EN-онтологии.

    ``pos`` фильтрует по префиксу id (``'n'``/``'v'``/… у мульти-POS; ``None`` — все). Слово,
    встречающееся в нескольких синсетах, берёт offset лексикографически первого (``node_ids``
    отсортированы) — детерминированный выбор.
    """
    out: Dict[str, str] = {}
    for nid in en_ontology.node_ids:
        if ":" in nid:
            pfx, off = nid.split(":", 1)
            if pos is not None and pfx != pos:
                continue
        else:
            off = nid
        for lem in en_ontology.labels.get(nid, ()):
            w = str(lem).strip().lower()
            if w and w not in out:
                out[w] = off
    return out


def _shared_gens(words, word_to_off: Dict[str, str], lang: str) -> List[str]:
    """D5: дифференции → имена ОБЩИХ генераторов (``ili:<offset>`` либо ``<lang>:<слово>``)."""
    out: List[str] = []
    seen: set = set()
    for w in words:
        off = word_to_off.get(str(w).lower())
        g = f"ili:{off}" if off else f"{lang}:{w}"
        if g not in seen:
            seen.add(g)
            out.append(g)
    return sorted(out)


@dataclass
class AnchorResult:
    """D5: якорь = общий узел EN↔RU (по ILI-offset) + дифференции в ОБЩЕМ базисе генераторов.

    ``gens_en``/``gens_ru`` — собственные дифференции узла, отображённые в общие генераторы
    (``ili:<offset>`` для слов с ILI-offset; ``en:<слово>``/``ru:<слово>`` — языколокальные).
    ``delta_en_ru = gens_en \\ gens_ru`` (EN-специфичное), ``delta_ru_en`` — наоборот.
    ``reversible`` = якорь добавляет **одну и ту же** дифференцию в обоих языках
    (``gens_en == gens_ru``) — со-локация смысла после моста (безпотерность).
    """

    offset: str
    en_id: Optional[str]
    ru_id: Optional[str]
    gens_en: List[str] = field(default_factory=list)        # общие генераторы EN-узла
    gens_ru: List[str] = field(default_factory=list)        # общие генераторы RU-узла
    delta_en_ru: List[str] = field(default_factory=list)    # EN-специфичные (нет в RU)
    delta_ru_en: List[str] = field(default_factory=list)    # RU-специфичные (нет в EN)
    reversible: bool = False


def anchor_pairs(en_ontology, ru_ontology, ru_tab: str, ids_en, ids_ru,
                 diffs_en: Dict[str, List[str]] = None,
                 diffs_ru: Dict[str, List[str]] = None,
                 pos: str = "n") -> List[AnchorResult]:
    """D5: построить якоря EN↔RU по ILI-offset (общий узел) + дифференции в общем базисе.

    EN-offset берётся из id синсета (``'n:00001740' -> '00001740'``), RU-offset — по лемме через
    ``omw-ru.tab`` (``ru_offset_map``). Общий offset ⇒ EN-узел и RU-узел = один смысл (якорь).
    ``diffs_en``/``diffs_ru`` — ``{узел: [own-дифференции]}`` (если заданы — заполняются
    ``gens_*``/``delta_*``/``reversible``).
    """
    ru_to_off = ru_offset_map(ru_tab, pos)
    en_wo = en_word_offsets(en_ontology, pos)
    en_by_off: Dict[str, str] = {}
    for nid in ids_en:
        if ":" in nid:
            pfx, off = nid.split(":", 1)
            if pfx == pos:
                en_by_off.setdefault(off, nid)
    ru_by_off: Dict[str, str] = {}
    for nid in ids_ru:
        if str(nid).startswith("__"):
            continue
        for lem in ru_ontology.labels.get(nid, ()):
            off = ru_to_off.get(str(lem).lower())
            if off:
                ru_by_off.setdefault(off, nid)
                break
    diffs_en = diffs_en or {}
    diffs_ru = diffs_ru or {}
    out: List[AnchorResult] = []
    for off in sorted(set(en_by_off) & set(ru_by_off)):
        en_id, ru_id = en_by_off[off], ru_by_off[off]
        gens_en = _shared_gens(diffs_en.get(en_id, ()), en_wo, "en")
        gens_ru = _shared_gens(diffs_ru.get(ru_id, ()), ru_to_off, "ru")
        out.append(AnchorResult(
            offset=off, en_id=en_id, ru_id=ru_id, gens_en=gens_en, gens_ru=gens_ru,
            delta_en_ru=sorted(set(gens_en) - set(gens_ru)),
            delta_ru_en=sorted(set(gens_ru) - set(gens_en)),
            reversible=(gens_en == gens_ru)))
    return out


def compose_en_from_ru(anchor: "AnchorResult", q: int = None) -> dict:
    """D5: точная межъязыковая композиция в ОБЩЕМ базисе (``Z_q^D``).

    Строит one-hot базис по генераторам якоря и проверяет точное равенство

        v_en = v_ru − Δ_ru_en + Δ_en_ru,

    где ``Δ_ru_en = gens_ru − gens_en`` (RU-специфичные), ``Δ_en_ru`` — EN-специфичные. Алгебра
    точна **всегда** (перенос языка = одна обратимая векторная операция); ``lossless`` показывает,
    добавляют ли оба языка одну и ту же дифференцию (``anchor.reversible``), т.е. якорь — чистая
    со-локация смысла.
    """
    from src.fractal_features import FeatureBasis
    gens = sorted(set(anchor.gens_en) | set(anchor.gens_ru)
                  | set(anchor.delta_en_ru) | set(anchor.delta_ru_en) | {"__anchor_zero__"})
    basis = FeatureBasis(gens, q=q, mode="onehot")
    v_en = basis.vector(anchor.gens_en)          # пусто -> нулевой вектор (а не e_placeholder)
    v_ru = basis.vector(anchor.gens_ru)
    d_ru = basis.vector(anchor.delta_ru_en)
    d_en = basis.vector(anchor.delta_en_ru)
    recon = v_ru - d_ru + d_en
    return {"offset": anchor.offset, "en_id": anchor.en_id, "ru_id": anchor.ru_id,
            "exact": bool(recon == v_en), "lossless": bool(anchor.reversible),
            "v_en": v_en, "v_ru": v_ru, "delta_en_ru": d_en, "delta_ru_en": d_ru}


def cross_lingual_report(en_ontology, ru_ontology, ru_tab: str, limit: int = 1500, seed: int = 0,
                         pos: str = "n") -> dict:
    """D5: полный прогон якорей EN↔RU на подвыборке (покрытие моста, якоря, со-локация).

    Для каждого языка берётся ``language_frame`` (каркас D1), дифференции — из ISA-рёбер
    (``own_features``). Отчёт (честные числа): покрытие дифференций ILI-мостом, число якорей,
    доля «безпотерянных» якорей (``gens_en == gens_ru``) и доля точной композиции.
    """
    from src.diff_basis import language_frame, own_features
    cf_en, edges_en, ids_en = language_frame(en_ontology, limit, seed, pos=pos)
    cf_ru, edges_ru, ids_ru = language_frame(ru_ontology, limit, seed)
    diffs_en: Dict[str, List[str]] = {}
    for p, c in edges_en:
        diffs_en.setdefault(c, own_features(cf_en, p, c))
    diffs_ru: Dict[str, List[str]] = {}
    for p, c in edges_ru:
        diffs_ru.setdefault(c, own_features(cf_ru, p, c))
    anchors = anchor_pairs(en_ontology, ru_ontology, ru_tab, ids_en, ids_ru,
                           diffs_en=diffs_en, diffs_ru=diffs_ru, pos=pos)
    words_en = {w for ws in diffs_en.values() for w in ws}
    words_ru = {w for ws in diffs_ru.values() for w in ws}
    en_wo = en_word_offsets(en_ontology, pos)
    ru_wo = ru_offset_map(ru_tab, pos)
    cov_en = sum(1 for w in words_en if w in en_wo)
    cov_ru = sum(1 for w in words_ru if w in ru_wo)
    n = len(anchors)
    lossless = sum(1 for a in anchors if a.reversible)
    exact = sum(1 for a in anchors if compose_en_from_ru(a)["exact"])
    return {
        "limit": limit, "seed": seed, "pos": pos,
        "n_en_ids": len(ids_en), "n_ru_ids": len(ids_ru),
        "diff_words_en": len(words_en), "diff_words_ru": len(words_ru),
        "cov_en": (cov_en / len(words_en)) if words_en else float("nan"),
        "cov_ru": (cov_ru / len(words_ru)) if words_ru else float("nan"),
        "n_anchors": n,
        "frac_lossless": (lossless / n) if n else float("nan"),
        "frac_exact": (exact / n) if n else float("nan"),
        "sample": [{"offset": a.offset, "en_id": a.en_id, "ru_id": a.ru_id,
                    "gens_en": a.gens_en, "gens_ru": a.gens_ru, "lossless": a.reversible}
                   for a in anchors[:5]],
    }

