# ==============================================================================
# ФАЙЛ: test_unilan.py
# НАЗНАЧЕНИЕ: Тесты unilan: общий базис генераторов EN↔RU, со-локация эквивалентов.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``unilan``: слова двух языков в ОДНОМ базисе; эквиваленты со-локализованы."""

from src.ontology_io import Ontology
from src.unilan import build_unilan, shared_feature_sets


def _onto(name, nid, lemma):
    return Ontology(name=name, node_ids=(nid,), labels={nid: (lemma,)},
                    parents={nid: ()}, glosses={nid: lemma})


def _tab(tmp_path):
    p = tmp_path / "omw-ru.tab"
    p.write_text("00001740-n" + chr(9) + "rus:lemma" + chr(9) + "мужской" + chr(10),
                 encoding="utf-8")
    return str(p)


def test_unilan_cross_lingual_colocation(tmp_path):
    """Общий ILI-offset -> один генератор -> одинаковый вектор у эквивалентов (co-location)."""
    en = _onto("en", "n:00001740", "male")
    ru = _onto("ru", "1-N", "мужской")
    tab = _tab(tmp_path)
    feat, senses, sfeat, stats = shared_feature_sets(en, ru, tab, ["n:00001740"], ["1-N"], pos=None)
    assert feat["male"] == ("ili:n:00001740",)
    assert feat["мужской"] == ("ili:n:00001740",)
    assert stats["full"]["n_anchors"] == 1
    assert stats["full"]["frac_colocated"] == 1.0
    assert stats["full"]["frac_anchor_shared"] == 1.0
    assert stats["full"]["mean_ili_jaccard"] == 1.0

    vm, st = build_unilan(en, ru, tab, ["n:00001740"], ["1-N"], pos=None)
    assert vm.has("male") and vm.has("мужской")
    assert vm.word_vector("male") == vm.word_vector("мужской")          # co-location
    assert vm.word_vector("male").distance(vm.word_vector("мужской")) == 0.0

    vm2, st2 = build_unilan(en, ru, tab, ["n:00001740"], ["1-N"], pos=None, shared_only=True)
    assert st2["mode"] == "shared"
    assert vm2.word_vector("male") == vm2.word_vector("мужской")        # нормализованный базис


def test_unilan_local_only_stays_distinct(tmp_path):
    """Слово без общего offset остаётся языколокальным -> НЕ со-локализуется."""
    en = _onto("en", "n:00001740", "male")
    ru = _onto("ru", "1-N", "инакой")          # нет в .tab -> генератор ru:локал
    vm, stats = build_unilan(en, ru, _tab(tmp_path), ["n:00001740"], ["1-N"], pos=None)
    assert stats["full"]["n_anchors"] == 0
    assert vm.word_vector("male") != vm.word_vector("инакой")
