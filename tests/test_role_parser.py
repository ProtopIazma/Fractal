# ==============================================================================
# ФАЙЛ: test_role_parser.py
# НАЗНАЧЕНИЕ: Тесты ролевой разборки по частям речи (type-driven SVO).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``role_parser``: токены → {pred, agent, patient} по типам."""

from src.multipos import build_typed_ontology
from src.role_parser import assign_roles
from src.word_vectors import WordVectors

_MINI = [
    ({"n:1": ["cat"]}, {"n:1": []}, {"n:1": "a small feline"}, "entity"),
    ({"n:2": ["dog"]}, {"n:2": []}, {"n:2": "a canine"}, "entity"),
    ({"n:3": ["bird"]}, {"n:3": []}, {"n:3": "a flying creature"}, "entity"),
    ({"v:1": ["see"]}, {"v:1": []}, {"v:1": "to perceive"}, "action"),
    ({"a:1": ["big"]}, {"a:1": []}, {"a:1": "large in size"}, "property"),
]
_LEX = {"feline", "canine", "perceive", "small", "large", "size", "flying", "creature"}


def _wv() -> WordVectors:
    return WordVectors(build_typed_ontology(_MINI), _LEX)


def test_svo_roles():
    wv = _wv()
    assert assign_roles(["cat", "see", "dog"], wv) == {"pred": "see", "agent": "cat", "patient": "dog"}
    assert assign_roles(["dog", "see", "cat"], wv) == {"pred": "see", "agent": "dog", "patient": "cat"}


def test_modifier_attaches_to_entity():
    """Прилагательное (``property``) крепится к следующей сущности (EN): agent = ['big','dog']."""
    wv = _wv()
    r = assign_roles(["big", "dog", "see", "cat"], wv)
    assert r == {"pred": "see", "agent": ["big", "dog"], "patient": "cat"}


def test_modifier_on_patient_and_ru_order():
    wv = _wv()
    # EN: прил. перед сущ. -> крепится к СЛЕДУЮЩЕЙ (пациент)
    assert assign_roles(["dog", "see", "big", "cat"], wv) == \
        {"pred": "see", "agent": "dog", "patient": ["big", "cat"]}
    # RU: прил. после сущ. (adj_pos="post") -> крепится к ПРЕДЫДУЩЕЙ
    assert assign_roles(["dog", "see", "cat", "big"], wv, adj_pos="post") == \
        {"pred": "see", "agent": "dog", "patient": ["big", "cat"]}


def test_extra_roles_via_cues():
    """Доп. роли (recipient/instrument/location) — по предлогу-маркеру перед сущностью."""
    wv = _wv()
    r = assign_roles(["dog", "see", "cat", "with", "bird"], wv, cues={"with": "instrument"})
    assert r == {"pred": "see", "instrument": "bird", "agent": "dog", "patient": "cat"}
    r2 = assign_roles(["dog", "see", "cat", "to", "bird"], wv, cues={"to": "recipient"})
    assert r2["recipient"] == "bird" and r2["agent"] == "dog" and r2["patient"] == "cat"


def test_no_action_fallback_and_unknown():
    wv = _wv()
    assert assign_roles(["cat", "dog"], wv) == {"agent": "cat", "patient": "dog"}   # без предиката
    assert assign_roles(["zzz"], wv) == {}                                          # неизвестное слово
    assert assign_roles(["cat", "zzz", "see"], wv) == {"pred": "see", "agent": "cat"}
