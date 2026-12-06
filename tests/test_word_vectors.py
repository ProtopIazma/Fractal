# ==============================================================================
# ФАЙЛ: test_word_vectors.py
# НАЗНАЧЕНИЕ: Тесты моста «слова -> векторы» (лемма -> синсет -> признаки -> вектор).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``word_vectors``: слово -> вектор; работа PhraseLayout/FractalMemory на словах."""

import os

import pytest

from src.fractal_memory import FractalMemory
from src.multipos import build_typed_ontology
from src.phrase_vector import PhraseLayout
from src.word_vectors import WordVectors

_WN_VERB = os.path.join("data", "wordnet", "data.verb")
_GOLDEN = ("n:00007846", "n:09624168", "n:09619168", "n:09605289",
           "n:10287213", "n:10787470", "n:10285313", "n:10084295")

_MINI = [
    ({"n:1": ["cat", "kitty"]}, {"n:1": []}, {"n:1": "a small feline animal"}, "entity"),
    ({"n:2": ["dog"]}, {"n:2": []}, {"n:2": "a canine animal"}, "entity"),
    ({"v:1": ["see"]}, {"v:1": []}, {"v:1": "to perceive with eyes"}, "action"),
]
_LEX = {"feline", "canine", "animal", "perceive"}


def _wv() -> WordVectors:
    return WordVectors(build_typed_ontology(_MINI), _LEX)


def test_word_to_vector_and_synonym():
    wv = _wv()
    assert wv.has("cat") and wv.has("see") and not wv.has("zzz")
    assert wv.vector("cat") == wv.vector("kitty")           # леммы одного синсета -> один вектор
    assert wv.vector("cat").distance(wv.vector("dog")) > 0.0
    assert len(wv.senses("cat")) == 1


def test_sentence_over_words_with_layout_and_memory():
    wv = _wv()
    L = wv.layout()
    m = FractalMemory(L)
    m.remember({"pred": "see", "agent": "cat", "patient": "dog"}, "a")
    m.remember({"pred": "see", "agent": "dog", "patient": "cat"}, "b")
    assert m.recall({"pred": "see", "agent": "dog", "patient": "cat"})[0][0] == "b"
    assert m.recall({"pred": "see", "agent": "cat", "patient": "dog"})[0][0] == "a"


def test_mode_hashed_keeps_identities():
    """Плотные (hashed) генераторы: те же аддитивные тождества, что и one-hot."""
    wv1 = WordVectors(build_typed_ontology(_MINI), _LEX, mode="onehot")
    wv2 = WordVectors(build_typed_ontology(_MINI), _LEX, mode="hashed")
    for wv in (wv1, wv2):
        assert wv.vector("cat") == wv.vector("kitty")
        assert wv.vector("cat") != wv.vector("dog")


@pytest.mark.skipif(not os.path.exists(_WN_VERB), reason="нет data/wordnet (multi-POS)")
def test_word_vectors_real_wordnet():
    wv = WordVectors.from_wordnet("data/wordnet", {"human", "male", "female", "adult", "child"},
                                  ids=_GOLDEN)
    for w in ("man", "woman", "person", "boy", "girl"):
        assert wv.has(w)
    assert wv.vector("man") != wv.vector("woman")
    assert wv.vector("man").distance(wv.vector("person")) > 0.0


def test_polysemy_type_filter():
    """Тип как грубый фильтр: у полисемичного слова выбираем смыслы нужного типа."""
    mp = build_typed_ontology([
        ({"n:1": ["bark"]}, {"n:1": []}, {"n:1": "the sound of a dog"}, "entity"),
        ({"v:1": ["bark"]}, {"v:1": []}, {"v:1": "to make a barking sound"}, "action"),
    ])
    wv = WordVectors(mp, {"sound", "dog", "make", "barking"})
    assert set(wv.types("bark")) == {"entity", "action"}
    assert wv.senses_of_type("bark", "action") == ["v:1"]
    assert wv.vector("bark", type="action") != wv.vector("bark", type="entity")
    assert wv.vector("bark") != wv.vector("bark", type="action")
    with pytest.raises(KeyError):
        wv.vector("bark", type="property")
