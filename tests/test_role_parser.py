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
    ({"v:1": ["see"]}, {"v:1": []}, {"v:1": "to perceive"}, "action"),
]
_LEX = {"feline", "canine", "perceive", "small"}


def _wv() -> WordVectors:
    return WordVectors(build_typed_ontology(_MINI), _LEX)


def test_svo_roles():
    wv = _wv()
    assert assign_roles(["cat", "see", "dog"], wv) == {"pred": "see", "agent": "cat", "patient": "dog"}
    assert assign_roles(["dog", "see", "cat"], wv) == {"pred": "see", "agent": "dog", "patient": "cat"}


def test_no_action_fallback_and_unknown():
    wv = _wv()
    assert assign_roles(["cat", "dog"], wv) == {"agent": "cat", "patient": "dog"}   # без предиката
    assert assign_roles(["zzz"], wv) == {}                                          # неизвестное слово
    assert assign_roles(["cat", "zzz", "see"], wv) == {"pred": "see", "agent": "cat"}
