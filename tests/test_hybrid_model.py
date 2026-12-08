# ==============================================================================
# ФАЙЛ: test_hybrid_model.py
# НАЗНАЧЕНИЕ: Тесты адаптера HybridModel (геометрия BerkovichModel + алгебра VectorModel).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``hybrid_model``: единый доступ к геометрии и алгебре."""

from src.berkovich_encoder import BerkovichEncoder
from src.berkovich_model import BerkovichModel
from src.hybrid_model import HybridModel
from src.multipos import build_typed_ontology
from src.ontology_io import Ontology
from src.padic_object import build_padic_tree
from src.vector_model import VectorModel


def _geometry() -> BerkovichModel:
    onto = Ontology(
        name="t", node_ids=("entity", "animal", "cat", "dog"),
        labels={"entity": ("entity",), "animal": ("animal",),
                "cat": ("cat", "кошка"), "dog": ("dog",)},
        parents={"entity": (), "animal": ("entity",), "cat": ("animal",), "dog": ("animal",)},
    )
    t = build_padic_tree(onto, synthetic_root=False)
    enc = BerkovichEncoder(t.n_nodes, dim=max(2, t.max_depth), q=t.q, seed=0)
    return BerkovichModel(t, enc, lang="en", root="entity")


def _algebra() -> VectorModel:
    mp = build_typed_ontology([
        ({"n:1": ["cat", "кошка"]}, {"n:1": []}, {"n:1": "a small feline"}, "entity"),
        ({"n:2": ["dog"]}, {"n:2": []}, {"n:2": "a canine"}, "entity"),
        ({"v:1": ["see"]}, {"v:1": []}, {"v:1": "to perceive"}, "action"),
    ])
    return VectorModel(mp, {"feline", "canine", "perceive"})


def _hybrid() -> HybridModel:
    return HybridModel(_geometry(), _algebra())


def test_geometry_and_algebra_access():
    h = _hybrid()
    assert h.classify("cat")                            # геометрия: узел найден
    assert h.has("cat") and h.type("cat") == "entity"   # алгебра: слово есть, тип
    v = h.vector("cat")
    assert v is not None and not v.is_zero()


def test_explain_combines():
    h = _hybrid()
    rec = h.explain("cat")
    assert rec["in_algebra"] and rec["type"] == "entity"
    assert rec["geometry"] and rec["support"] > 0
    assert rec["address"]["form_subaddress"] == "form:cat"


def test_hybrid_address_synonyms_and_homonyms():
    """Адресация: вектор (под-адрес формы + чтения) и геометрия (адрес узла) в одном ответе."""
    h = _hybrid()
    a = h.address("cat")
    assert a["form_subaddress"] == "form:cat"
    assert a["readings"] and a["readings"][0]["form"] == "cat#1"
    assert a["geometry"] and a["geometry"][0]["node"] == "cat"
    assert a["geometry"][0]["address"][:len(a["geometry"][0]["node_address"])] == \
        a["geometry"][0]["node_address"]                        # адрес = узел + под-адрес формы


def test_sentence_memory_delegate():
    h = _hybrid()
    h.remember({"pred": "see", "agent": "cat", "patient": "dog"}, "a")
    h.remember({"pred": "see", "agent": "dog", "patient": "cat"}, "b")
    assert h.recall({"pred": "see", "agent": "dog", "patient": "cat"})[0][0] == "b"
    assert h.info()["geometry"]["n_nodes"] == h.tree.n_nodes


def test_place_with_type_filter():
    """Тип как грубый отбор: кандидаты аннотируются и (по умолчанию) ранжируются по типу."""
    h = _hybrid()
    r = h.place("cat", type="entity")
    assert r and all(c["type_match"] for c in r)             # тип совпал -> отобраны
    r2 = h.place("cat", type="action")
    assert r2 and not any(c["type_match"] for c in r2)       # нет совпадений -> все с пометкой


class _FakeGeo:
    """Заглушка геометрии: ``place`` возвращает заранее заданных кандидатов."""

    def __init__(self, cands):
        self._c = cands

    def place(self, word, level=None):
        return [dict(x) for x in self._c]

    def classify(self, word, level=None):
        return []

    def info(self):
        return {"n_nodes": 0}


def test_place_boost_and_filter():
    """Boosting: совпавший типом — первым; filter=True — несовпавшие отброшены."""
    cands = [{"node": "n1", "lemmas": ["cat"]}, {"node": "n2", "lemmas": ["see"]}]
    h = HybridModel(_FakeGeo(cands), _algebra())
    r = h.place("zzz", type="action")                        # boost по умолчанию
    assert [c["node"] for c in r] == ["n2", "n1"]            # совпавший типом вперёд
    rf = h.place("zzz", type="action", filter=True)
    assert [c["node"] for c in rf] == ["n2"] and all(c["type_match"] for c in rf)


def test_hybrid_save_load(tmp_path):
    """Связка «геометрия + алгебра» сохраняется/загружается целиком."""
    h = _hybrid()
    h.remember({"pred": "see", "agent": "cat", "patient": "dog"}, "a")
    d = str(tmp_path / "hm")
    assert len(h.save(d)) == 64
    h2 = HybridModel.load(d)
    assert h2.classify("cat")                                # геометрия работает
    assert h2.type("cat") == "entity"                        # алгебра работает
    assert h2.recall({"pred": "see", "agent": "cat", "patient": "dog"})[0][0] == "a"
