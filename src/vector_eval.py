# ==============================================================================
# ФАЙЛ: vector_eval.py
# НАЗНАЧЕНИЕ: Proxy-оценка векторного слоя (Фаза 6): синонимы/гиперонимы/роли/актив-пассив/G.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — docs/SPEC_VECTORS.md.
# ==============================================================================
"""Proxy-оценка векторного слоя (Фаза 6).

Честная оговорка: контекстного корпуса/бенчмарка в сборке нет (как и для WSD), поэтому это
**proxy-метрики свойств** представления, а не качество на естественном тексте:

  * синоним (один узел / равные признаки)  -> ``d_p ≈ 0``;
  * гипероним (признаки родителя ⊆ ребёнка) -> ``0 < d_p``;
  * несвязанные                             -> ``d_p`` больше (монотонность syn ≤ hyper ≤ unrel);
  * перестановка ролей                      -> ``d_p > 0``, а мешок слов ``= 0``;
  * актив/пассив (те же роли)               -> ``0``;
  * грамматика ``G``                        -> доля шаринга (указатели) среди узлов.

Все расстояния — ультраметрика ``d_p`` (``fractal_vector``); формулы и инварианты —
``docs/SPEC_VECTORS.md`` §8.
"""
from __future__ import annotations

from statistics import mean
from typing import Dict, Iterable, List, Tuple

__all__ = ["word_proxies", "sentence_proxies", "grammar_proxies", "run_eval"]


def _mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return float(mean(xs)) if xs else float("nan")


def word_proxies(cf, synonyms, hypernyms, unrelated) -> Dict[str, float]:
    """Синонимы/гиперонимы/несвязанные: средние ``d_p`` + монотонность ``syn ≤ hyper ≤ unrel``."""
    s = [cf.vector(a).distance(cf.vector(b)) for a, b in synonyms]
    h = [cf.vector(a).distance(cf.vector(b)) for a, b in hypernyms]
    u = [cf.vector(a).distance(cf.vector(b)) for a, b in unrelated]
    sm, hm, um = _mean(s), _mean(h), _mean(u)
    return {"syn_mean": sm, "hyper_mean": hm, "unrel_mean": um,
            "monotone": bool(sm <= hm <= um)}


def _bag(layout, slots: Dict[str, str]):
    """Мешок слов: сумма векторов филлеров в пространстве понятий (без ролей)."""
    total = None
    for role in ("pred", "agent", "patient"):
        val = slots.get(role)
        if val is None:
            continue
        for w in ([val] if isinstance(val, str) else val):
            v = layout.concepts.vector(w)
            total = v if total is None else total + v
    return total


def sentence_proxies(layout, perm_a, perm_b, ap_a, ap_b) -> Dict[str, float]:
    """Роли: перестановка различима, актив/пассив совпадают, мешок слов коллизирует."""
    perm = layout.distance(layout.encode(perm_a), layout.encode(perm_b))
    ap = layout.distance(layout.encode(ap_a), layout.encode(ap_b))
    bag = _bag(layout, perm_a).distance(_bag(layout, perm_b))
    return {"role_perm_dist": perm, "active_passive_dist": ap, "bag_dist": bag,
            "roles_ok": bool(perm > 0.0 and ap == 0.0 and bag == 0.0)}


def grammar_proxies(gv, layout, sentences) -> Dict[str, float]:
    """Сжатие ``G``: доля указателей (шаринг) среди узлов после пополнения словаря."""
    forms = [gv.form_of(layout, s) for s in sentences]
    for f in forms:
        gv.record(f)
    nodes = sum(gv.size(f) for f in forms)
    refs = sum(gv.n_refs(gv.encode(f)) for f in forms)
    return {"forms": len(gv.defs), "nodes": nodes, "refs": refs,
            "ref_share": refs / max(1, nodes)}


def run_eval(cf, layout, gv, *, synonyms=(), hypernyms=(), unrelated=(),
             perm=(None, None), ap=(None, None), sentences=()) -> Dict[str, float]:
    """Собрать все proxy-метрики в один словарь (лишние части пропускаются)."""
    out = dict(word_proxies(cf, synonyms, hypernyms, unrelated))
    a, b = perm
    if a is not None and b is not None:
        out.update(sentence_proxies(layout, a, b, ap[0], ap[1]))
    if sentences:
        out.update(grammar_proxies(gv, layout, sentences))
    return out
