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


def test_unilan_concepts_translator_and_g(tmp_path):
    """Слой концептов: переводчик ru->en через концепт; G строится над концептами."""
    from src.unilan import build_unilan_concepts
    en = _onto("en", "n:00001740", "male")
    ru = _onto("ru", "1-N", "мужской")
    ul, stats = build_unilan_concepts(en, ru, _tab(tmp_path), ["n:00001740"], ["1-N"], pos=None)
    assert stats["n_concepts"] == 1 and stats["n_concepts_both"] == 1
    # концепт = общий ILI-ключ; вектор — общие генераторы (без слов)
    assert ul.concepts_of("мужской", "ru") == ["n:00001740"]
    assert ul.concepts_of("male", "en") == ["n:00001740"]
    assert ul.forms_of("n:00001740", "en") == ["male"]
    assert ul.translate("мужской", "ru", "en") == ["male"]            # переводчик
    assert ul.translate("male", "en", "ru") == ["мужской"]
    # G над концептами: фраза из концептов кодируется
    v = ul.encode({"agent": "n:00001740"})
    assert v is not None and not v.is_zero()


def test_unilan_roundtrip_converges_and_keeps_original(tmp_path):
    """Многократный перевод туда-сюда: сходится (фикс-точка), исходное слово сохраняется."""
    from src.unilan import build_unilan_concepts
    en = Ontology(name="en", node_ids=("n:00001740",),
                  labels={"n:00001740": ("run", "running")}, parents={"n:00001740": ()},
                  glosses={"n:00001740": "run"})
    ru = Ontology(name="ru", node_ids=("1-N",),
                  labels={"1-N": ("бежать", "бегать")}, parents={"1-N": ()},
                  glosses={"1-N": "бежать"})
    tab = tmp_path / "omw-ru.tab"
    tab.write_text("00001740-n" + chr(9) + "rus:lemma" + chr(9) + "бежать" + chr(10)
                   + "00001740-n" + chr(9) + "rus:lemma" + chr(9) + "бегать" + chr(10),
                   encoding="utf-8")
    ul, _ = build_unilan_concepts(en, ru, str(tab), ["n:00001740"], ["1-N"], pos=None)
    assert ul.forms_of("n:00001740", "en") == ["run", "running"]
    assert ul.forms_of("n:00001740", "ru") == ["бегать", "бежать"]
    # раунд 1: бежать -> en-формы; раунд 2: -> ru-формы (кластер синонимов)
    assert ul.roundtrip("бежать", "ru", "en", rounds=2) == ["бегать", "бежать"]
    # дальше — устойчиво (фикс-точка): 2 и 6 раундов совпадают, исходное слово сохранено
    assert ul.roundtrip("бежать", "ru", "en", rounds=2) == ul.roundtrip("бежать", "ru", "en", rounds=6)
    assert "бежать" in ul.roundtrip("бежать", "ru", "en", rounds=6)
