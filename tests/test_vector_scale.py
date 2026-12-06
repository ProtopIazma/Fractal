# ==============================================================================
# ФАЙЛ: test_vector_scale.py
# НАЗНАЧЕНИЕ: Тесты масштабных агрегатов (d_p распределения, recall@1).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``vector_scale``: гиперонимы >0, кросс-тип ≈1, recall@1 = 1."""

from src.fractal_features import ConceptFeatures
from src.fractal_memory import FractalMemory
from src.multipos import build_typed_ontology, node_type
from src.phrase_vector import PhraseLayout
from src.vector_scale import (cross_type_stats, hypernym_stats, memory_stats,
                              stats, vector_collisions)

_MINI = [
    ({"n:1": ["person"]}, {"n:1": []}, {"n:1": ""}, "entity"),
    ({"n:2": ["man"]}, {"n:2": ["n:1"]}, {"n:2": ""}, "entity"),
    ({"n:3": ["woman"]}, {"n:3": ["n:1"]}, {"n:3": ""}, "entity"),
    ({"v:1": ["see"]}, {"v:1": []}, {"v:1": ""}, "action"),
    ({"v:2": ["run"]}, {"v:2": []}, {"v:2": ""}, "action"),
]


def _cf(onto):
    # признаки: id -> [тип, сам id] (тип впереди — грубейшее различение; id — различает синсеты)
    return ConceptFeatures({n: [f"type:{node_type(onto, n)}", n]
                            for n in onto.node_ids if not n.startswith("__")})


def test_stats():
    assert stats([]) == {"n": 0}
    r = stats([0.0, 0.5, 0.5, 1.0])
    assert r["n"] == 4 and r["min"] == 0.0 and r["max"] == 1.0 and r["frac_pos"] == 0.75


def test_vector_collisions():
    cf = ConceptFeatures({"a": ["x"], "b": ["x"], "c": ["y"]})
    r = vector_collisions([cf.vector("a"), cf.vector("b"), cf.vector("c")])
    assert r["n"] == 3 and r["distinct"] == 2 and r["collisions"] == 1


def test_hypernym_and_cross_type():
    onto = build_typed_ontology(_MINI)
    cf = _cf(onto)
    ids = [n for n in onto.node_ids if not n.startswith("__")]
    h = hypernym_stats(cf, onto, ids)
    assert h["n"] == 2 and h["frac_distinct"] == 1.0     # man->person, woman->person (тип совпал)
    c = cross_type_stats(cf, onto, ids, lambda n: node_type(onto, n), n=50, seed=0)
    assert c["n"] > 0 and c["frac_distinct"] == 1.0       # разные типы всегда различимы


def test_memory_recall_at1():
    onto = build_typed_ontology(_MINI)
    cf = _cf(onto)
    L = PhraseLayout(cf)
    m = FractalMemory(L)
    qs = []
    for i, (pred, ag, pt) in enumerate([("v:1", "n:2", "n:3"), ("v:2", "n:3", "n:2")]):
        slots = {"pred": pred, "agent": ag, "patient": pt}
        m.remember(slots, f"s{i}")
        qs.append((slots, f"s{i}"))
    r = memory_stats(m, qs)
    assert r["n"] == 2 and r["at1"] == 1.0
