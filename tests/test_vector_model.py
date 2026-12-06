# ==============================================================================
# ФАЙЛ: test_vector_model.py
# НАЗНАЧЕНИЕ: Тесты фасада VectorModel (слова -> векторы -> предложения -> память).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``vector_model``: тип слова, предложение, память, info."""

from src.multipos import build_typed_ontology
from src.vector_model import VectorModel

_MINI = [
    ({"n:1": ["cat"]}, {"n:1": []}, {"n:1": "a small feline"}, "entity"),
    ({"n:2": ["dog"]}, {"n:2": []}, {"n:2": "a canine pet"}, "entity"),
    ({"v:1": ["see"]}, {"v:1": []}, {"v:1": "to perceive"}, "action"),
]
_LEX = {"feline", "canine", "perceive", "small", "pet"}


def _vm() -> VectorModel:
    return VectorModel(build_typed_ontology(_MINI), _LEX)


def test_words_and_types():
    vm = _vm()
    assert vm.has("cat") and vm.has("see")
    assert vm.type("cat") == "entity" and vm.type("see") == "action"


def test_sentence_and_memory():
    vm = _vm()
    s = vm.sentence({"pred": "see", "agent": "cat", "patient": "dog"})
    assert not s.is_zero()
    vm.remember({"pred": "see", "agent": "cat", "patient": "dog"}, "a")
    vm.remember({"pred": "see", "agent": "dog", "patient": "cat"}, "b")
    assert vm.recall({"pred": "see", "agent": "dog", "patient": "cat"})[0][0] == "b"
    assert vm.recall({"pred": "see", "agent": "cat", "patient": "dog"})[0][0] == "a"


def test_info():
    vm = _vm()
    vm.remember({"pred": "see", "agent": "cat", "patient": "dog"})
    info = vm.info()
    assert info["words"] >= 3 and info["phrases"] == 1 and info["mode"] == "onehot"


def test_save_load(tmp_path):
    """Самодостаточные save/load: слова+типы+память в одном файле."""
    vm = _vm()
    vm.remember({"pred": "see", "agent": "cat", "patient": "dog"}, "a")
    vm.remember({"pred": "see", "agent": "dog", "patient": "cat"}, "b")
    p = str(tmp_path / "vm.json")
    assert len(vm.save(p)) == 64
    vm2 = VectorModel.load(p)
    assert vm2.has("cat") and vm2.type("cat") == "entity" and vm2.type("see") == "action"
    assert vm2.recall({"pred": "see", "agent": "dog", "patient": "cat"})[0][0] == "b"
    assert not vm2.sentence({"pred": "see", "agent": "cat", "patient": "dog"}).is_zero()
