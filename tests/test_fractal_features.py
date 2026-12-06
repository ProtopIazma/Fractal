# ==============================================================================
# ФАЙЛ: test_fractal_features.py
# НАЗНАЧЕНИЕ: Тесты признакового слоя: |понятие| = Σ |признак|, DAG-конъюнкция, принцип.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``fractal_features``: аддитивный принцип |человек|+|мужской_пол|=|мужчина|.

Проверяем на синтетическом DAG (всегда) и на реальном WordNet (если есть ``data/wordnet``).
"""

import os

import pytest

from src.fractal_features import ConceptFeatures, concept_feature_sets, own_features
from src.ontology_io import Ontology, load_wordnet

LEX = {"human", "male", "female", "adult", "child"}
_IDS = ("person", "male person", "female person", "adult", "man", "woman", "boy", "girl")


def _mini_onto() -> Ontology:
    """Мини-DAG, повторяющий структуру WordNet вокруг person/male/female/adult."""
    return Ontology(
        name="mini",
        node_ids=("organism", "person", "male person", "female person", "adult",
                  "man", "woman", "boy", "girl"),
        labels={
            "organism": ("organism",),
            "person": ("person", "individual"),
            "male person": ("male person", "male"),
            "female person": ("female person", "female"),
            "adult": ("adult", "grownup"),
            "man": ("man", "adult male"),
            "woman": ("woman", "adult female"),
            "boy": ("boy", "male child"),
            "girl": ("girl", "female child"),
        },
        parents={
            "organism": (),
            "person": ("organism",),
            "male person": ("person",),
            "female person": ("person",),
            "adult": ("person",),
            "man": ("male person", "adult"),
            "woman": ("female person", "adult"),
            "boy": ("male person",),
            "girl": ("female person",),
        },
        glosses={"person": "a human being"},
    )


def _cf(onto: Ontology) -> ConceptFeatures:
    return ConceptFeatures(concept_feature_sets(onto, _IDS, LEX))


def test_own_features_matches_lexicon():
    assert own_features(["male child", "boy"], LEX) == {"male", "child"}
    assert own_features(["a human being"], LEX) == {"human"}
    assert own_features(["something unrelated"], LEX) == set()


def test_feature_sets_preserve_conjunction():
    cf = _cf(_mini_onto())
    assert set(cf.features("person")) == {"human"}
    assert set(cf.features("male person")) == {"human", "male"}
    assert set(cf.features("man")) == {"human", "male", "adult"}      # конъюнкция male ∧ adult
    assert set(cf.features("boy")) == {"human", "male", "child"}


def test_type_features_ordered_first():
    """Типовые признаки — в младших разрядах ⇒ кросс-тип различается на ведущем разряде."""
    cf = ConceptFeatures({"a": ["x", "type:entity"], "b": ["x", "type:action"]})
    assert cf.basis.features[0].startswith("type:")
    assert cf.vector("a").vq(cf.vector("b")) == 0                # различие на разряде 0 => d_p = 1


def test_additive_principle_mini():
    cf = _cf(_mini_onto())
    assert cf.vector("person") + cf.feature_vector("male") == cf.vector("male person")
    assert cf.vector("male person") - cf.feature_vector("male") == cf.vector("person")
    assert cf.vector("male person") + cf.feature_vector("child") == cf.vector("boy")
    assert cf.vector("man") - cf.feature_vector("male") == \
        cf.feature_vector("adult") + cf.vector("person")
    assert cf.vector("man") - cf.feature_vector("adult") == cf.vector("male person")
    assert cf.vector("woman") == cf.vector("female person") + cf.feature_vector("adult")


def test_invertibility_random_sums_mini():
    cf = _cf(_mini_onto())
    a, b = cf.vector("man"), cf.vector("boy")
    assert (a + b) - b == a
    assert (a - b) + b == a


_WN = os.path.join("data", "wordnet", "data.noun")
_GOLDEN = ("00007846", "09624168", "09619168", "09605289",
           "10287213", "10787470", "10285313", "10084295")


@pytest.mark.skipif(not os.path.exists(_WN), reason="нет data/wordnet (WordNet)")
def test_additive_principle_real_wordnet():
    """Принцип на реальном WordNet: single_parent его ломает, а DAG-слой — сохраняет."""
    onto = load_wordnet(os.path.dirname(_WN))
    cf = ConceptFeatures(concept_feature_sets(onto, _GOLDEN, LEX))
    for f in ("human", "male", "female", "adult", "child"):
        assert f in cf.basis.features
    # |person| (00007846) + |male| = |male person| (09624168)
    assert cf.vector("00007846") + cf.feature_vector("male") == cf.vector("09624168")
    # |male person| + |child| = |boy| (10285313)
    assert cf.vector("09624168") + cf.feature_vector("child") == cf.vector("10285313")
    # |man| (10287213) − |male| = |person| + |adult|
    assert cf.vector("10287213") - cf.feature_vector("male") == \
        cf.vector("00007846") + cf.feature_vector("adult")
    # |woman| (10787470) = |female person| + |adult|
    assert cf.vector("10787470") == cf.vector("09619168") + cf.feature_vector("adult")
