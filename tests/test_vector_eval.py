# ==============================================================================
# ФАЙЛ: test_vector_eval.py
# НАЗНАЧЕНИЕ: Тесты proxy-оценки векторного слоя (синонимы/гиперонимы/роли/актив-пассив/G).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``vector_eval``: монотонность dist, различие ролей, коллизия мешка, сжатие G."""

from src.fractal_features import ConceptFeatures
from src.global_vector import GlobalVector
from src.phrase_vector import PhraseLayout
from src.vector_eval import grammar_proxies, run_eval, sentence_proxies, word_proxies

_FEATS = {
    "cat":   ["entity", "animal", "feline"],
    "kitty": ["entity", "animal", "feline"],          # синоним cat
    "dog":   ["entity", "animal", "canine"],
    "wolf":  ["entity", "animal", "canine", "wild"],  # wolf ⊇ dog (dog — гипероним)
    "human": ["entity", "human"],
    "see":   ["action", "perception"],
    "run":   ["action", "motion"],
}

_S1 = {"pred": "see", "agent": "cat", "patient": "dog"}
_S2 = {"pred": "see", "agent": "dog", "patient": "cat"}


def test_word_proxies_monotone():
    cf = ConceptFeatures(_FEATS)
    r = word_proxies(cf, [("cat", "kitty")], [("wolf", "dog")], [("cat", "human")])
    assert r["syn_mean"] == 0.0                        # синоним -> один вектор
    assert r["hyper_mean"] > 0.0                       # гипероним различим
    assert r["unrel_mean"] > r["hyper_mean"]           # несвязанные дальше
    assert r["monotone"] is True


def test_sentence_proxies():
    L = PhraseLayout(ConceptFeatures(_FEATS))
    r = sentence_proxies(L, _S1, _S2, _S1, _S1)
    assert r["role_perm_dist"] > 0.0                   # перестановка ролей различима
    assert r["active_passive_dist"] == 0.0             # те же роли -> один вектор
    assert r["bag_dist"] == 0.0                        # мешок слов НЕ различает
    assert r["roles_ok"] is True


def test_grammar_proxies():
    L = PhraseLayout(ConceptFeatures(_FEATS))
    G = GlobalVector(L.q)
    sentences = [_S1, _S2, {"pred": "run", "agent": "cat"}]
    r = grammar_proxies(G, L, sentences)
    assert r["forms"] > 0 and r["nodes"] > 0
    assert r["refs"] > 0                               # повторы -> указатели (шаринг)
    assert 0.0 < r["ref_share"] <= 1.0


def test_run_eval_smoke():
    cf = ConceptFeatures(_FEATS)
    L = PhraseLayout(cf)
    G = GlobalVector(L.q)
    out = run_eval(cf, L, G,
                   synonyms=[("cat", "kitty")], hypernyms=[("wolf", "dog")],
                   unrelated=[("cat", "human")],
                   perm=(_S1, _S2), ap=(_S1, _S1),
                   sentences=[_S1, _S2])
    for key in ("syn_mean", "hyper_mean", "unrel_mean", "monotone",
                "role_perm_dist", "active_passive_dist", "bag_dist", "roles_ok",
                "forms", "ref_share"):
        assert key in out
