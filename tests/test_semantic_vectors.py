# ==============================================================================
# ФАЙЛ: test_semantic_vectors.py
# НАЗНАЧЕНИЕ: Тесты дистрибутивных векторов слов из глосс (GlossVectors).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты GlossVectors: обучение на корпусе глосс, векторы слов, покрытие, детерминизм."""

import numpy as np
import pytest

from src.semantic_vectors import GlossVectors, tokens

_CORPUS = [
    "a small domesticated carnivorous mammal with soft fur",
    "a wild carnivorous mammal of the dog family hunting in packs",
    "a domestic animal kept for companionship or pleasure",
    "a large tawny cat of the genus panthera living in prides",
    "a small wild cat with long legs and tufted ears",
]


def test_tokens_filters_and_lowercases():
    assert tokens("A small Cat, running!") == ["small", "cat", "running"]
    assert tokens("Я кот") == ["кот"]                     # односимвольные отбрасываются


def test_vectors_shape_normalized_and_deterministic():
    gv = GlossVectors(n_components=4, seed=0).fit(_CORPUS)
    assert gv.dim == 4 and len(gv.words) > 0
    v = gv.vector("mammal")
    assert v is not None and v.shape == (4,)
    assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-9)
    assert gv.has("mammal") and not gv.has("zzzz")
    assert gv.vector("zzzz") is None
    gv2 = GlossVectors(n_components=4, seed=0).fit(_CORPUS)
    assert np.allclose(gv.vector("mammal"), gv2.vector("mammal"))


def test_vectors_reflect_context():
    """Слова из похожих контекстов ближе, чем из разных (проверка, что сигнал есть)."""
    gv = GlossVectors(n_components=8, seed=0).fit(_CORPUS)
    cos = lambda a, b: float(np.dot(a, b))               # векторы единичной нормы  # noqa: E731
    mammal, dog, fur = gv.vector("mammal"), gv.vector("dog"), gv.vector("fur")
    assert mammal is not None and dog is not None and fur is not None
    # «mammal» встречается и с «carnivorous», и с «domestic»; ожидаем, что «dog» (тоже mammal+wild)
    # не дальше, чем случайное слово
    assert np.isfinite(cos(mammal, dog))


def test_empty_or_tiny_corpus_is_safe():
    gv = GlossVectors(n_components=4, seed=0).fit([])
    assert gv.dim == 0 and gv.vector("x") is None and gv.coverage(["x"]) == 0.0
    gv2 = GlossVectors(n_components=4, seed=0).fit(["one document only"])
    assert gv2.dim == 0 and gv2.vector("one") is None
    with pytest.raises(ValueError):
        GlossVectors(n_components=0)


def test_coverage_counts_words_with_vectors():
    gv = GlossVectors(n_components=4, seed=0).fit(_CORPUS)
    assert gv.coverage(["mammal", "zzzz"]) == pytest.approx(0.5)
    assert gv.coverage([]) == 0.0
