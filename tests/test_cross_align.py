# ==============================================================================
# ФАЙЛ: test_cross_align.py
# НАЗНАЧЕНИЕ: Тесты D4 — согласование дифференций EN↔RU по общим леммам (ILI-ключ).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``cross_align``: общий генератор для дифференций с общей леммой."""

from src.cross_align import align_diffs, share_key
from src.ontology_io import Ontology


def _onto(name, labels):
    ids = tuple(n["id"] for n in labels)
    return Ontology(name=name, node_ids=ids,
                    labels={n["id"]: tuple(n["lem"]) for n in labels}, parents={})


def test_share_key_and_align():
    en = _onto("en", [{"id": "en1", "lem": ["cat", "feline"]},
                      {"id": "en2", "lem": ["man"]}])
    ru = _onto("ru", [{"id": "ru1", "lem": ["кошка", "cat"]},      # "cat" — общая лемма
                      {"id": "ru2", "lem": ["мужчина"]}])
    k = share_key(en, ru, en.node_ids, ru.node_ids)
    assert k["cat"] == "cat" and k["кошка"] == "кошка"
    diffs_en = {"en1": ["cat", "animal"], "en2": ["male"]}
    diffs_ru = {"ru1": ["кошка", "cat"], "ru2": ["мужской"]}
    r = align_diffs(diffs_en, diffs_ru, en, ru)
    assert "cat" in r["shared"]                       # совпадает лемма -> общий генератор
    assert r["n_shared"] >= 1
    assert 0.0 <= r["shared_frac"] <= 1.0
