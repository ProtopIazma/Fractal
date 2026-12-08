# ==============================================================================
# ФАЙЛ: test_addressing.py
# НАЗНАЧЕНИЕ: Тесты слоя адресации: под-адрес формы (синонимы) + номер смысла (омонимы).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``addressing``: синонимы различимы под-адресом, но близки; омоним нумеруется."""

from src.addressing import AddressedVectors, form_subaddress, subaddress_digits
from src.ontology_io import Ontology
from src.word_vectors import WordVectors


def _wv() -> WordVectors:
    onto = Ontology(
        name="tiny",
        node_ids=("s1", "s2", "s3"),
        labels={"s1": ("cat", "feline"), "s2": ("bank",), "s3": ("bank",)},
        parents={},
        glosses={"s1": "animal pet", "s2": "money finance", "s3": "river water"},
    )
    lex = {"cat", "feline", "bank", "animal", "pet", "money", "finance", "river", "water"}
    return WordVectors(onto, lex, ids=("s1", "s2", "s3"))


def test_synonyms_get_distinct_subaddress_but_stay_close():
    """Синонимы: общий адрес значения (старшие разряды), разные под-адреса формы (младший)."""
    av = AddressedVectors(_wv())
    v_cat, v_feline = av.vector("cat"), av.vector("feline")
    assert v_cat != v_feline                       # теперь различимы (раньше склеивались)
    d_syn = v_cat.distance(v_feline)
    d_other = v_cat.distance(av.vector("bank#1"))  # чужой смысл
    assert d_syn > 0.0
    assert d_syn < d_other                         # но ближе, чем чужой смысл (общий адрес значения)
    assert form_subaddress("Cat") == "form:cat"
    assert av.distance("cat", "feline") == d_syn


def test_homonym_numbered_readings():
    """Омоним: смыслы нумеруются, каждому чтению — адрес его смысла."""
    av = AddressedVectors(_wv())
    rs = av.readings("bank")
    assert [r["ordinal"] for r in rs] == [1, 2]
    assert rs[0]["form"] == "bank#1" and rs[1]["form"] == "bank#2"
    assert rs[0]["sense_id"] != rs[1]["sense_id"]
    assert rs[0]["vector"] != rs[1]["vector"]          # разные смыслы -> разные адреса
    assert av.vector("bank#2") == rs[1]["vector"]
    assert av.vector("bank#1").distance(av.vector("bank#2")) > 0.0
    assert av.address("bank#1") == av.wv.sense_features(rs[0]["sense_id"])


def test_subaddress_digits_deterministic():
    d = subaddress_digits("cat", 47, 3)
    assert d == subaddress_digits("cat", 47, 3)
    assert len(d) == 3 and all(0 <= x < 47 for x in d)
