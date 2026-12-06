# ==============================================================================
# ФАЙЛ: test_global_vector.py
# НАЗНАЧЕНИЕ: Тесты глобального вектора G: указатели, безпотерянность, MDL, рост.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``global_vector``: G как безпотерянная фрактальная грамматика с указателями."""

import pytest

from src.fractal_features import ConceptFeatures
from src.fractal_vector import FractalVector
from src.global_vector import GlobalVector
from src.phrase_vector import PhraseLayout

_FEATS = {
    "cat":   ["entity", "animal", "feline"],
    "dog":   ["entity", "animal", "canine"],
    "wolf":  ["entity", "animal", "canine", "wild"],
    "human": ["entity", "human"],
    "see":   ["action", "perception"],
    "run":   ["action", "motion"],
}

_S1 = {"pred": "see", "agent": "cat", "patient": "dog"}
_S2 = {"pred": "see", "agent": "cat", "patient": "wolf"}


def _setup(min_ref_size: int = 1):
    layout = PhraseLayout(ConceptFeatures(_FEATS))
    return layout, GlobalVector(layout.q, min_ref_size=min_ref_size)


def test_value_matches_phrase_layout():
    L, G = _setup()
    form = G.form_of(L, _S1)
    assert G.value(form, L) == L.encode(_S1)


def test_lossless_round_trip_when_empty():
    """Пустой G: сжатие = инлайн; разворот возвращает исходную форму; потерь нет."""
    L, G = _setup()
    form = G.form_of(L, _S1)
    prog = G.encode(form)
    assert G.n_refs(prog) == 0
    assert G.decode(prog) == form
    assert G.value(G.decode(prog), L) == L.encode(_S1)


def test_reference_shares_subforms_and_is_lossless():
    L, G = _setup()
    s1 = G.form_of(L, _S1)
    s2 = G.form_of(L, _S2)
    G.record(s1)                                   # добавляем S1 (и его слоты) в словарь
    # повторное кодирование S1 — один указатель
    p1 = G.encode(s1)
    assert p1[0] == "R" and G.size(p1) == 1
    assert G.value(p1, L) == L.encode(_S1)            # безпотерянность через указатель
    # S2 делит с предком pred/agent: две ссылки + один инлайн (patient=wolf)
    p2 = G.encode(s2)
    assert G.n_refs(p2) == 2
    assert G.decode(p2) == s2
    assert G.value(p2, L) == L.encode(_S2)


def test_mdl_reference_threshold():
    """MDL: при min_ref_size=2 атомы (размер 1) НЕ ссылаются, фразы (размер>1) — ссылаются."""
    L, G1 = _setup(min_ref_size=1)
    L, G2 = _setup(min_ref_size=2)
    s1, s2 = G1.form_of(L, _S1), G1.form_of(L, _S2)
    G1.record(s1)
    G2.record(s1)
    assert G1.n_refs(G1.encode(s2)) == 2           # атомы ссылаются
    assert G2.n_refs(G2.encode(s2)) == 0           # атомы инлайнятся (size 1 < 2)
    assert G2.encode(s1)[0] == "R"                 # а целая фраза — ссылается (size > 1)


def test_dictionary_grows_with_sharing():
    """Словарь растёт, но общие подформы хранятся один раз (как в архиваторе)."""
    L, G = _setup()
    sentences = [
        {"pred": "see", "agent": "cat", "patient": "dog"},
        {"pred": "see", "agent": "cat", "patient": "wolf"},
        {"pred": "see", "agent": "human", "patient": "dog"},
        {"pred": "run", "agent": "cat"},
        {"pred": "run", "agent": "dog"},
    ]
    forms = [G.form_of(L, s) for s in sentences]
    for f in forms:
        G.record(f)
    total_nodes = sum(G.size(f) for f in forms)
    assert len(G.defs) < total_nodes                 # дедупликация/шаринг работают
    # каждый вектор фразы точно восстанавливается из словаря
    for f, s in zip(forms, sentences):
        assert G.value(G.encode(f), L) == L.encode(s)


def test_errors():
    L, G = _setup()                                  # G.q = 11
    with pytest.raises(ValueError):
        G.phrase()                                   # пустая фраза
    with pytest.raises(ValueError):
        GlobalVector(4)                              # составная база
    with pytest.raises(ValueError):
        G.slot("agent", FractalVector([0, 0, 0], 3))  # q вектора (3) != G.q (11)


def test_save_load_roundtrip(tmp_path):
    """Сохранение/загрузка G (JSON): словарь форм и значения сохраняются."""
    L, G = _setup()
    f = G.form_of(L, _S1)
    G.record(f)
    p = str(tmp_path / "gv.json")
    assert len(G.save(p)) == 64                       # sha256
    G2 = GlobalVector.load(p)
    assert G2.defs == G.defs and G2.q == G.q
    assert G2.value(G2.encode(f), L) == L.encode(_S1)
