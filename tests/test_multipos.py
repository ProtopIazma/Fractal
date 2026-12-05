# ==============================================================================
# ФАЙЛ: test_multipos.py
# НАЗНАЧЕНИЕ: Тесты мульти-POS типизированного дерева (типовой корень entity/action/…).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``multipos``: типовой корень, пространство имён по POS, тип как признак."""

import os
from collections import Counter

import pytest

from src.fractal_features import ConceptFeatures
from src.multipos import (
    ROOT,
    build_typed_ontology,
    load_ruwordnet_multipos,
    load_wordnet_multipos,
    node_type,
    parse_wordnet,
    type_features,
)
from src.padic_object import build_padic_tree

_WN_VERB = os.path.join("data", "wordnet", "data.verb")
_RU_DB = os.path.join("data", "ruwordnet", "ruwordnet.db")

# минимальный фрагмент data.verb: 'respire' -> hypernym 'breathe'
_VERB_TEXT = (
    "00002325 29 v 01 respire 1 01 @ 00001740 v 0000 | breathe\n"
    "00001740 29 v 01 breathe 0 00 | to draw air\n"
)


def _mini():
    return build_typed_ontology([
        ({"10": ["dog"]}, {"10": []}, {}, "entity"),
        ({"20": ["run"]}, {"20": []}, {}, "action"),
        ({"30": ["breathe"]}, {"30": []}, {}, "action"),
    ])


def test_parse_wordnet_verb_minimal():
    lab, par, gl = parse_wordnet(_VERB_TEXT, "v")
    assert lab["00002325"] == ["respire"] and lab["00001740"] == ["breathe"]
    assert par["00002325"] == ["00001740"]              # @ -> hypernym
    assert par["00001740"] == []
    assert gl["00001740"] == "to draw air"


def test_build_typed_ontology_structure():
    o = _mini()
    assert ROOT in o.node_ids
    assert "__type_entity__" in o.node_ids and "__type_action__" in o.node_ids
    assert o.parents["10"] == ("__type_entity__",)
    assert o.parents["20"] == ("__type_action__",)
    assert o.parents["__type_entity__"] == (ROOT,)
    assert o.parents[ROOT] == ()
    assert node_type(o, "10") == "entity" and node_type(o, "20") == "action"
    assert type_features(o)["10"] == frozenset({"type:entity"})


def test_typed_tree_type_level():
    """Геометрия: __root__ (0) -> типовые узлы (1) -> синсеты POS (2)."""
    t = build_padic_tree(_mini(), synthetic_root=False)
    ix = t.index()
    assert t.depth(ix["__type_entity__"]) == 1
    assert t.depth(ix["__type_action__"]) == 1
    assert t.depth(ix["10"]) == 2


def test_types_are_distinguished_in_vector_space():
    cf = ConceptFeatures(type_features(_mini()))
    assert cf.vector("10") != cf.vector("20")           # entity != action
    assert cf.vector("10").distance(cf.vector("20")) > 0.0
    assert cf.vector("20") == cf.vector("30")           # оба action -> один тип-признак


@pytest.mark.skipif(not os.path.exists(_WN_VERB), reason="нет data/wordnet (multi-POS)")
def test_load_wordnet_multipos_real():
    o = load_wordnet_multipos("data/wordnet")
    for t in ("__type_entity__", "__type_action__", "__type_property__", "__type_manner__"):
        assert t in o.node_ids
    # пространство имён по POS: одинаковый offset -> разные узлы
    assert "n:00001740" in o.node_ids and "v:00001740" in o.node_ids
    assert node_type(o, "n:00001740") == "entity"        # entity
    assert node_type(o, "v:00001740") == "action"         # breathe
    assert node_type(o, "a:00001740") == "property"       # able
    c = Counter(node_type(o, n) for n in o.node_ids if not n.startswith("__"))
    assert c["entity"] > 50000 and c["action"] > 5000 and c["property"] > 5000


@pytest.mark.skipif(not os.path.exists(_RU_DB), reason="нет data/ruwordnet")
def test_load_ruwordnet_multipos_real():
    o = load_ruwordnet_multipos("data/ruwordnet/ruwordnet.db")
    for t in ("__type_entity__", "__type_action__", "__type_property__"):
        assert t in o.node_ids
    c = Counter(node_type(o, n) for n in o.node_ids if not n.startswith("__"))
    assert c["entity"] > 20000 and c["action"] > 5000 and c["property"] > 10000


def test_errors():
    with pytest.raises(FileNotFoundError):
        load_wordnet_multipos("no_such_dir")
