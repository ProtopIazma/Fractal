# ==============================================================================
# ФАЙЛ: test_diff_basis.py
# НАЗНАЧЕНИЕ: Тесты базиса дифференций Δ (взаимовычислимость: v=u+Δ, v−Δ=u).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``diff_basis``: разложение ребра на дифференции и обратимость."""

from src.diff_basis import edge_delta, reversibility_report
from src.fractal_features import ConceptFeatures, concept_feature_sets
from src.ontology_io import Ontology


def _cf():
    onto = Ontology(
        name="mini",
        node_ids=("person", "male person", "adult", "man", "boy"),
        labels={"person": ("person",), "male person": ("male person",),
                "adult": ("adult",), "man": ("man",), "boy": ("boy",)},
        parents={"person": (), "male person": ("person",), "adult": ("person",),
                 "man": ("male person", "adult"), "boy": ("male person",)},
    )
    return ConceptFeatures(concept_feature_sets(
        onto, ("person", "male person", "adult", "man", "boy"), {"human", "male", "adult", "child"}))


def test_edge_delta_and_reversibility():
    cf = _cf()
    # v = u + Δ, и Δ = Σ own(child)
    for parent, child in (("person", "male person"), ("male person", "man"), ("male person", "boy")):
        d = edge_delta(cf, parent, child)
        assert cf.vector(parent) + d == cf.vector(child)      # обратимо: v = u + Δ
        assert cf.vector(child) - d == cf.vector(parent)      # u = v − Δ
        own = [w for w in cf.features(child) if w not in set(cf.features(parent))]
        assert cf.basis.vector(own) == d                      # Δ собран из дифференций
    r = reversibility_report(cf, [("person", "male person"), ("person", "adult"),
                                  ("male person", "man"), ("male person", "boy")])
    assert r["edges"] == 4 and r["exact_frac"] == 1.0
