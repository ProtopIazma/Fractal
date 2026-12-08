# ==============================================================================
# ФАЙЛ: test_cross_align.py
# НАЗНАЧЕНИЕ: Тесты D4 — согласование дифференций EN↔RU по общим леммам (ILI-ключ).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``cross_align``: общий генератор для дифференций с общей леммой."""

from src.cross_align import align_diffs, en_word_offsets, share_key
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


def test_anchor_pairs_and_compose(tmp_path):
    """D5: общий offset -> якорь EN↔RU (один смысл); композиция точна, со-локация безпотерна."""
    from src.cross_align import anchor_pairs, compose_en_from_ru
    tab = tmp_path / "omw-ru.tab"
    tab.write_text("00001740-n" + chr(9) + "rus:lemma" + chr(9) + "мужской" + chr(10),
                   encoding="utf-8")
    en = _onto("en", [{"id": "n:00001740", "lem": ["male"]}])
    ru = _onto("ru", [{"id": "1-N", "lem": ["мужской"]}])
    en_wo = en_word_offsets(en)
    assert en_wo["male"] == "00001740"
    # совпадающая дифференция (male / мужской -> один и тот же ILI-offset) => безпотерянный якорь
    anchors = anchor_pairs(en, ru, str(tab), ids_en=["n:00001740"], ids_ru=["1-N"],
                           diffs_en={"n:00001740": ["male"]}, diffs_ru={"1-N": ["мужской"]},
                           pos="n")
    assert len(anchors) == 1
    a = anchors[0]
    assert a.en_id == "n:00001740" and a.ru_id == "1-N" and a.offset == "00001740"
    assert a.gens_en == ["ili:00001740"] and a.gens_ru == ["ili:00001740"]
    assert a.reversible and a.delta_en_ru == [] and a.delta_ru_en == []
    c = compose_en_from_ru(a)
    assert c["exact"] is True and c["lossless"] is True and c["v_en"] == c["v_ru"]
    # RU-дифференция без ILI-offset -> якорь расходится, но композиция всё равно точна (Δ≠∅)
    a2 = anchor_pairs(en, ru, str(tab), ids_en=["n:00001740"], ids_ru=["1-N"],
                      diffs_en={"n:00001740": ["male"]}, diffs_ru={"1-N": ["нечто"]},
                      pos="n")[0]
    assert not a2.reversible and a2.delta_ru_en == ["ru:нечто"] and a2.delta_en_ru == ["ili:00001740"]
    c2 = compose_en_from_ru(a2)
    assert c2["exact"] is True and c2["lossless"] is False


def test_cross_lingual_report(tmp_path):
    """D5: отчёт по якорям (покрытие/со-локация) на мини-онтологиях; алгебра точна всегда."""
    from src.cross_align import cross_lingual_report
    tab = tmp_path / "omw-ru.tab"
    tab.write_text("00001740-n" + chr(9) + "rus:lemma" + chr(9) + "мужской" + chr(10),
                   encoding="utf-8")
    en = _onto("en", [{"id": "n:00001740", "lem": ["male"]}])
    ru = _onto("ru", [{"id": "1-N", "lem": ["мужской"]}])
    r = cross_lingual_report(en, ru, str(tab), limit=10, seed=0, pos="n")
    assert r["n_anchors"] == 1
    assert r["frac_exact"] == 1.0 and r["frac_lossless"] == 1.0
    assert r["sample"][0]["offset"] == "00001740"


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
