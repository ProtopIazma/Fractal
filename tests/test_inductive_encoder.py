# ==============================================================================
# ФАЙЛ: test_inductive_encoder.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Тесты индуктивного энкодера: признаки, обучение, морфологическая генерализация (слово вне онтологии)."""

import numpy as np
import pytest

from src.inductive_encoder import InductiveEncoder, ngram_features, semantic_features
from src.ontology_io import Ontology
from src.padic_object import build_padic_tree


def _onto():
    ids = ("thing", "animal", "mineral", "cat", "dog", "fox", "iron", "gold", "quartz")
    par = {"thing": (), "animal": ("thing",), "mineral": ("thing",),
           "cat": ("animal",), "dog": ("animal",), "fox": ("animal",),
           "iron": ("mineral",), "gold": ("mineral",), "quartz": ("mineral",)}
    return Ontology(name="t", node_ids=ids, labels={k: (k,) for k in ids}, parents=par)


def test_ngram_features_deterministic_and_normalized():
    v = ngram_features("cat", (1, 2, 3), 256)
    assert v.shape == (256,)
    assert v.sum() == pytest.approx(1.0)
    assert np.array_equal(v, ngram_features("cat", (1, 2, 3), 256))
    assert np.array_equal(v, ngram_features("CAT", (1, 2, 3), 256))       # регистронезависимо


def test_ngram_features_morph_tokens():
    """morph=True: те же размер и L1-норма, но вектор отличается; детерминизм."""
    a = ngram_features("cats-dog", (1, 2, 3), 512)
    b = ngram_features("cats-dog", (1, 2, 3), 512, morph=True)
    assert a.shape == b.shape == (512,)
    assert b.sum() == pytest.approx(1.0)
    assert not np.array_equal(a, b)
    assert np.array_equal(b, ngram_features("cats-dog", (1, 2, 3), 512, morph=True))


def test_glossvec_mode_uses_distributional_vectors():
    """Режим 'glossvec': признаки = [n-граммы | вектор слова]; у отсутствующего слова — нули."""
    from src.semantic_vectors import GlossVectors

    corpus = ["a small domesticated carnivorous mammal with soft fur",
              "a wild carnivorous mammal of the dog family hunting in packs",
              "a large tawny cat of the genus panthera living in prides"]
    gv = GlossVectors(n_components=3, seed=0).fit(corpus)
    enc = InductiveEncoder(3, q=2, n_features=64, hidden=16, seed=0,
                           semantic="glossvec", vectors=gv)
    assert enc.sem_dim == gv.dim > 0
    X = enc._features(["mammal", "zzzz"], None)
    assert X.shape == (2, 64 + gv.dim)
    assert np.any(X[0, 64:]) and not np.any(X[1, 64:])
    enc.fit(["mammal", "cat"], np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            np.array([1.0, 1.0]), epochs=20, seed=0)
    assert isinstance(enc.address("mammal"), tuple)
    with pytest.raises(ValueError):
        InductiveEncoder(3, q=2, semantic="nope")


def test_semantic_features_and_gloss_fit():
    v = semantic_features("a small domesticated carnivorous mammal", 128)
    assert v.shape == (128,) and v.sum() == pytest.approx(1.0)
    enc = InductiveEncoder(2, q=2, n_features=64, hidden=16, seed=0)
    enc.fit(["cat", "dog"], np.array([[0.0, 0.0], [0.0, 1.0]]), np.array([1.0, 1.0]),
            glosses=["feline pet", "canine pet"], epochs=30, seed=0)
    addr = enc.address("cat", "feline pet")
    assert isinstance(addr, tuple) and np.all(np.asarray(addr) >= 0)


def test_fit_reduces_loss_and_reproduces_singulars():
    t = build_padic_tree(_onto(), synthetic_root=False)
    dim = max(2, t.max_depth)
    ix = t.index()
    words = ["cat", "dog", "fox", "iron", "gold", "quartz"]
    theta_t, level_t = [], []
    for w in words:
        addr = t.address(ix[w])
        p = np.zeros(dim)
        p[:len(addr)] = addr
        theta_t.append(p)
        level_t.append(t.depth(ix[w]))
    enc = InductiveEncoder(dim, q=t.q, n_features=256, hidden=32, seed=0)
    enc.fit(words, np.array(theta_t), np.array(level_t), epochs=300, lr=0.05, batch=8, seed=0)
    assert enc.loss_history_[-1] < enc.loss_history_[0]
    # обученные слова воспроизводятся: первый разряд адреса = группа (животное=0 / минерал=1)
    for w in words:
        assert enc.address(w)[0] == t.address(ix[w])[0]


def test_morphological_generalization_to_unseen_plurals():
    t = build_padic_tree(_onto(), synthetic_root=False)
    dim = max(2, t.max_depth)
    ix = t.index()
    sing = ["cat", "dog", "fox", "iron", "gold", "quartz"]
    plur = ["cats", "dogs", "foxes", "irons", "golds", "quartzes"]
    theta_t, level_t = [], []
    for w in sing:
        addr = t.address(ix[w])
        p = np.zeros(dim)
        p[:len(addr)] = addr
        theta_t.append(p)
        level_t.append(t.depth(ix[w]))
    enc = InductiveEncoder(dim, q=t.q, n_features=256, hidden=32, seed=0)
    enc.fit(sing, np.array(theta_t), np.array(level_t), epochs=400, lr=0.05, batch=8, seed=0)
    # формы во множественном числе НЕ обучались: должны притянуться к своему единственному числу
    ok = 0
    for w, s in zip(plur, sing):
        pred = enc.address(w)
        ok += bool(pred) and (pred[0] == t.address(ix[s])[0])
    assert ok >= 5                                    # 5/6 герерализуются по орфографии
