# ==============================================================================
# ФАЙЛ: test_phrase_vector.py
# НАЗНАЧЕНИЕ: Тесты фразового вектора: роли-блоки, перестановка ролей vs мешок, да/нет.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``phrase_vector``: |объект|+|действие|+|субъект| = |результат| (роли как блоки)."""

import pytest

from src.fractal_features import ConceptFeatures
from src.phrase_vector import PhraseLayout

# синтетический словарь: синоним (cat/kitty) и гипероним-связи (dog/wolf) — для метрик
_FEATS = {
    "cat":   ["entity", "animal", "feline"],
    "kitty": ["entity", "animal", "feline"],          # синоним cat: те же признаки
    "dog":   ["entity", "animal", "canine"],
    "wolf":  ["entity", "animal", "canine", "wild"],  # надмножество dog
    "human": ["entity", "human"],
    "see":   ["action", "perception"],
    "run":   ["action", "motion"],
    "big":   ["property", "size"],
}


def _layout() -> PhraseLayout:
    return PhraseLayout(ConceptFeatures(_FEATS))


def test_compose_and_decompose():
    L = _layout()
    v = L.encode({"pred": "see", "agent": "cat", "patient": "dog"})
    assert L.slot_vector(v, "pred") == L.concepts.vector("see")
    assert L.slot_vector(v, "agent") == L.concepts.vector("cat")
    assert L.slot_vector(v, "patient") == L.concepts.vector("dog")
    assert set(L.slots(v)) == {"pred", "agent", "patient"}


def test_role_permutation_but_bag_collides():
    """«кошка видит собаку» vs «собака видит кошку»: мешок совпадает, фразовый вектор — нет."""
    L = _layout()
    s1 = L.encode({"pred": "see", "agent": "cat", "patient": "dog"})
    s2 = L.encode({"pred": "see", "agent": "dog", "patient": "cat"})
    assert s1 != s2
    assert L.distance(s1, s2) > 0.0
    bag1 = L.concepts.vector("see") + L.concepts.vector("cat") + L.concepts.vector("dog")
    bag2 = L.concepts.vector("see") + L.concepts.vector("dog") + L.concepts.vector("cat")
    assert bag1 == bag2                                    # мешок слов НЕ различает роли


def test_order_invariance_active_passive():
    """Порядок слов и актив/пассив (те же роли) дают ОДИН вектор."""
    L = _layout()
    a = L.encode({"agent": "cat", "patient": "dog", "pred": "see"})   # другой порядок словаря
    b = L.encode({"pred": "see", "agent": "cat", "patient": "dog"})
    c = L.encode({"pred": "see", "agent": "cat", "patient": "dog"})   # «dog is seen by cat»
    assert a == b == c


def test_yesno_flag():
    L = _layout()
    slots = {"pred": "see", "agent": "cat", "patient": "dog"}
    ass = L.encode(slots)
    qst = L.encode(slots, flags=("question",))
    assert ass != qst
    assert not L.has_flag(ass, "question") and L.has_flag(qst, "question")
    assert L.distance(ass, qst) == 1.0


def test_invertibility_and_role_edit():
    L = _layout()
    v = L.encode({"pred": "see", "agent": "cat", "patient": "dog"})
    rb = L.role_vector("patient", "dog")
    assert (v - rb) + rb == v                              # обратимость
    assert L.slot_vector(v - rb, "patient").is_zero()      # роль «снята»
    v2 = (v - rb) + L.role_vector("patient", "wolf")       # замена филлера
    assert L.slot_vector(v2, "patient") == L.concepts.vector("wolf")


def test_distance_synonym_zero_and_semantic():
    L = _layout()
    s_cat = L.encode({"pred": "see", "agent": "cat", "patient": "dog"})
    s_kitty = L.encode({"pred": "see", "agent": "kitty", "patient": "dog"})
    assert L.distance(s_cat, s_kitty) == 0.0               # синоним -> один вектор
    s_wolf = L.encode({"pred": "see", "agent": "cat", "patient": "wolf"})
    s_human = L.encode({"pred": "see", "agent": "cat", "patient": "human"})
    assert L.distance(s_cat, s_wolf) > 0.0                 # другой филлер -> различимо
    # hypernym (dog~wolf) ближе, чем дальний концепт (dog~human)
    assert L.distance(s_cat, s_human) > L.distance(s_cat, s_wolf)


def test_role_vector_is_block_padded():
    L = _layout()
    rv = L.role_vector("agent", "cat")
    lo, hi = L.roles.index("agent") * L.dc, (L.roles.index("agent") + 1) * L.dc
    assert all(lo <= i < hi for i in rv.support())         # ненулевое только в своём блоке
    assert rv.coords.size == L.dim


def test_extra_roles_present():
    """Раскладка содержит доп. роли (recipient/instrument/location); их блок заполняется."""
    for r in ("recipient", "instrument", "location"):
        assert r in _layout().roles
    L = PhraseLayout(ConceptFeatures({"dog": ["d"], "cat": ["c"], "bird": ["b"], "see": ["a"]}))
    v = L.encode({"pred": "see", "agent": "dog", "patient": "cat", "instrument": "bird"})
    assert not L.slot_vector(v, "instrument").is_zero()
    assert L.slot_vector(v, "location").is_zero()          # пустая роль -> нулевой блок


def test_modifier_keeps_slot_type():
    """Модификатор даёт ТОЛЬКО контентные признаки: тип слота не меняется."""
    cf = ConceptFeatures({"dog": ["type:entity", "d"],
                          "big": ["type:property", "b"],
                          "see": ["type:action", "s"]})
    L = PhraseLayout(cf)
    base = L.slot_vector(L.encode({"pred": "see", "agent": "dog"}), "agent")
    mod = L.slot_vector(L.encode({"pred": "see", "agent": ["big", "dog"]}), "agent")
    j = base.vq(mod)
    assert j >= 0 and not L.concepts.basis.features[j].startswith("type:")


def test_errors():
    L = _layout()
    with pytest.raises(KeyError):
        L.encode({"object": "cat"})                        # роли нет в раскладке
    with pytest.raises(KeyError):
        L.flag_vector("nope")
    with pytest.raises(ValueError):
        PhraseLayout(L.concepts, roles=())
    with pytest.raises(TypeError):
        PhraseLayout("not concepts")
    with pytest.raises(KeyError):
        L.concepts.vector("unknown")                       # понятия нет -> KeyError
