# ==============================================================================
# ФАЙЛ: test_diff_basis.py
# НАЗНАЧЕНИЕ: Тесты базиса дифференций Δ (взаимовычислимость: v=u+Δ, v−Δ=u).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``diff_basis``: разложение ребра на дифференции и обратимость."""

from src.diff_basis import (compress_basis, compression_curve, decompose_report,
                            edge_delta, merged_report, own_features,
                            reversibility_report, verify_language)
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
    for parent, child in (("person", "male person"), ("male person", "man"), ("male person", "boy")):
        d = edge_delta(cf, parent, child)
        assert cf.vector(parent) + d == cf.vector(child)      # обратимо: v = u + Δ
        assert cf.vector(child) - d == cf.vector(parent)      # u = v − Δ
        assert cf.basis.vector(own_features(cf, parent, child)) == d  # Δ из дифференций
    r = reversibility_report(cf, [("person", "male person"), ("person", "adult"),
                                  ("male person", "man"), ("male person", "boy")])
    assert r["edges"] == 4 and r["exact_frac"] == 1.0


def test_decompose_report():
    cf = _cf()
    edges = [("person", "male person"), ("person", "adult"),
             ("male person", "man"), ("male person", "boy")]
    r = decompose_report(cf, edges)
    assert r["edges"] == 4 and r["exact_frac"] == 1.0
    assert r["delta_basis"] == 2                  # {adult, child} (male приходит из глосса-сиблинга)
    assert 0.0 < r["inherit_mean"] <= 1.0
    assert own_features(cf, "male person", "man") == ["adult"]


def test_verify_language():
    cf = _cf()
    edges = [("person", "male person"), ("person", "adult"),
             ("male person", "man"), ("male person", "boy")]
    r = verify_language(cf, edges, threshold=1.0)
    assert r["edges"] == 4
    assert r["exact_frac_before"] == 1.0 and r["exact_frac_after"] == 1.0   # и до, и после сжатия
    assert r["delta_merged"] <= r["delta_orig"]
    """D2: коррелированные дифференции (синонимы) сливаются в один генератор."""
    cf = _cf()
    edges = [("person", "male person"), ("person", "adult"),
             ("male person", "man"), ("male person", "boy")]
    r = merged_report(cf, edges, threshold=0.5)
    assert r["edges"] == 4 and r["exact_frac"] == 1.0
    assert r["delta_merged"] <= r["delta_orig"]                # слияние не увеличивает базис


def test_compress_basis_and_curve():
    """D2b: сжатие в генераторы по корреляции — базис уменьшается, различия и обратимость держатся."""
    cf = _cf()
    edges = [("person", "male person"), ("person", "adult"),
             ("male person", "man"), ("male person", "boy")]
    r = compress_basis(cf, edges, threshold=0.5)
    base = compress_basis(cf, edges, threshold=1.0)
    assert r["edges"] == 4 and r["n_concepts"] == 5
    assert 0.0 < r["compress"] <= 1.0
    assert 0.0 < r["distinct_frac"] <= 1.0
    assert r["distinct_frac"] >= base["distinct_frac"]      # сжатие не теряет различий сверх строгого
    assert r["reversible_frac"] == 1.0                        # π(v_child) = π(v_parent) + π(Δ) точно
    curve = compression_curve(cf, edges, thresholds=(1.0, 0.5))
    assert [c["threshold"] for c in curve] == [1.0, 0.5]
    assert curve[0]["compress"] == 1.0                        # строгий профиль -> без слияний
