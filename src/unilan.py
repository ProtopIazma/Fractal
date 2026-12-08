# ==============================================================================
# ФАЙЛ: unilan.py
# НАЗНАЧЕНИЕ: Сборка unilan — двуязычная (EN↔RU) векторная модель на ОБЩЕМ базисе генераторов.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §3, docs/SPEC_VECTORS.md.
# ==============================================================================
"""`unilan` — двуязычная (EN↔RU) векторная модель, собранная СЛИЯНИЕМ базисов дифференций.

Идея (дорожная карта после D5). Дифференции EN и RU отображаются в **общий базис** генераторов по
ILI-offset: ``ili:<offset>`` — общий смысл (слово-EN и слово-RU с этим offset получают ОДИН генератор),
``en:<слово>`` / ``ru:<слово>`` — языколокальные. Тогда эквиваленты (``dog``/``собака``) оказываются
**со-локализованными** (одинаковый вектор, ``d_p = 0``), а языколокальные части остаются различиями
(``Δ`` в D5). Языковые модели сохраняются **всегда** (для перевода); ``unilan`` — их общий слой.

Реализация — надстройка над словом→вектор (``WordVectors``/``VectorModel``): общий двуязычный набор
признаков ``{слово: [генератор]}`` строится функцией ``shared_feature_sets`` и оборачивается в
``VectorModel.from_features``.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from src.cross_align import _shared_gens, en_word_offsets, ru_offset_map
from src.fractal_features import concept_feature_sets
from src.semantic_vectors import tokens

__all__ = ["shared_feature_sets", "build_unilan"]


def _lang_words(onto, ids, word_to_off: Dict[str, str], lang: str):
    """Для ОДНОГО языка: ``{лемма: {генераторы}}``, ``{лемма: [sense_id]}``, ``{sense_id: [генератор]}``."""
    lex = set()
    for i in ids:
        lex |= set(tokens(" ".join(onto.labels.get(i, ())) + " " + str(onto.glosses.get(i, ""))))
    fs = concept_feature_sets(onto, ids, lex)
    words: Dict[str, set] = {}
    senses: Dict[str, List[str]] = {}
    sense_feat: Dict[str, List[str]] = {}
    for sid in ids:
        gens = _shared_gens(fs.get(sid, ()), word_to_off, lang)
        sense_feat[sid] = gens
        for lem in onto.labels.get(sid, ()):
            w = str(lem).strip().lower()
            if not w:
                continue
            words.setdefault(w, set()).update(gens)
            senses.setdefault(w, []).append(sid)
    return words, senses, sense_feat


def shared_feature_sets(en_onto, ru_onto, ru_tab: str, ids_en, ids_ru, pos: str = "n"):
    """Общий двуязычный набор признаков-генераторов + смыслы + честная статистика.

    Возвращает ``(feature_sets, senses, sense_features, stats)``, где ``feature_sets`` =
    ``{слово: (генератор, ...)}`` (ключи — леммы обоих языков). ``stats``: число слов по языкам,
    покрытие мостом (``cov_*`` — доля общих ``ili:``-генераторов), число якорей (общий offset) и
    доля со-локализованных эквивалентов (``frac_colocated``).
    """
    en_wo = en_word_offsets(en_onto, pos)
    ru_wo = ru_offset_map(ru_tab, pos)
    w_en, s_en, f_en = _lang_words(en_onto, ids_en, en_wo, "en")
    w_ru, s_ru, f_ru = _lang_words(ru_onto, ids_ru, ru_wo, "ru")

    feat: Dict[str, Tuple[str, ...]] = {w: tuple(sorted(g)) for w, g in w_en.items()}
    feat.update({w: tuple(sorted(g)) for w, g in w_ru.items()})
    senses: Dict[str, List[str]] = {**s_en, **s_ru}
    sense_feat: Dict[str, List[str]] = {**f_en, **f_ru}

    def cov(f: Dict[str, List[str]]) -> float:
        gens = {g for gs in f.values() for g in gs}
        return (sum(1 for g in gens if g.startswith("ili:")) / len(gens)) if gens else float("nan")

    # якоря EN↔RU (общий ILI-offset) и со-локация
    en_off: Dict[str, str] = {}
    ru_off: Dict[str, str] = {}
    for nid in ids_en:
        if ":" in nid:
            en_off.setdefault(nid.split(":", 1)[1], nid)
    for nid in ids_ru:
        for lem in ru_onto.labels.get(nid, ()):
            off = ru_wo.get(str(lem).lower())
            if off:
                ru_off.setdefault(off, nid)
                break
    common = set(en_off) & set(ru_off)

    def _ili(gens) -> set:
        return {g for g in gens if g.startswith("ili:")}

    shared_ok = 0
    jac: List[float] = []
    for o in common:
        en_ili = _ili(f_en.get(en_off[o], ()))
        ru_ili = _ili(f_ru.get(ru_off[o], ()))
        if f"ili:{o}" in en_ili and f"ili:{o}" in ru_ili:
            shared_ok += 1
        union = en_ili | ru_ili
        jac.append((len(en_ili & ru_ili) / len(union)) if union else 0.0)
    n_common = len(common)
    stats = {
        "n_words_en": len(w_en), "n_words_ru": len(w_ru), "n_words_total": len(feat),
        "cov_en": cov(f_en), "cov_ru": cov(f_ru),
        "n_anchors": n_common,
        "frac_anchor_shared": (shared_ok / n_common) if n_common else float("nan"),
        "mean_ili_jaccard": (sum(jac) / len(jac)) if jac else float("nan"),
        "frac_colocated": (sum(1 for o in common
                               if set(f_en.get(en_off[o], ())) == set(f_ru.get(ru_off[o], ())))
                           / n_common) if n_common else float("nan"),
        "n_ili_generators": len({g for gs in feat.values() for g in gs if g.startswith("ili:")}),
    }
    return feat, senses, sense_feat, stats


def build_unilan(en_onto, ru_onto, ru_tab: str, ids_en, ids_ru, pos: str = "n", mode: str = "onehot"):
    """Собрать двуязычную ``VectorModel`` на общем (EN↔RU) базисе генераторов + статистику.

    Возвращает ``(vm, stats)``; ``vm`` — ``VectorModel`` (слова обоих языков в ОДНОМ общем базисе,
    эквиваленты со-локализованы). Языковые модели остаются отдельно (для перевода).
    """
    from src.vector_model import VectorModel
    from src.word_vectors import WordVectors

    feat, senses, sense_feat, stats = shared_feature_sets(en_onto, ru_onto, ru_tab,
                                                          ids_en, ids_ru, pos=pos)
    wv = WordVectors.from_features(feat, mode=mode, senses=senses, sense_features=sense_feat)
    return VectorModel.from_features(wv), stats
