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


def test_align_by_ili_links_by_offset(tmp_path):
    """D4b: RU-лемма -> EN-offset -> EN-леммы (мост по смыслу, не по строке)."""
    from src.cross_align import align_by_ili
    tab = tmp_path / "omw-ru.tab"
    tab.write_text("00001740-n" + chr(9) + "rus:lemma" + chr(9) + "table_ru" + chr(10),
                   encoding="utf-8")
    ru_onto = _onto("ru", [{"id": "ru1", "lem": ["table_ru"]}])
    en_onto = _onto("en", [{"id": "n:00001740", "lem": ["table", "board"]}])
    r = align_by_ili({"ru1": ["table_ru"]}, str(tab), en_onto)
    assert r["n_linked"] == 1 and r["link_frac"] == 1.0
    assert r["sample"]["table_ru"][0] == "00001740"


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
