# ==============================================================================
# ФАЙЛ: test_berkovich_model.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Тесты руннабл-модели: save/load round-trip, classify слова, детект подмены (sha256)."""

import os

import numpy as np
import pytest

from src.berkovich_encoder import BerkovichEncoder, tree_targets
from src.berkovich_model import BerkovichModel
from src.ontology_io import Ontology
from src.padic_object import PadicTree, build_padic_tree


def _onto():
    return Ontology(
        name="t",
        node_ids=("entity", "animal", "mineral", "cat", "dog", "lion"),
        labels={"entity": ("entity", "существо"), "animal": ("animal", "животное"),
                "mineral": ("mineral", "минерал"), "cat": ("cat", "кошка"),
                "dog": ("dog", "собака"), "lion": ("lion", "лев")},
        parents={"entity": (), "animal": ("entity",), "mineral": ("entity",),
                 "cat": ("animal",), "dog": ("animal",), "lion": ("animal",)},
    )


def _model():
    t = build_padic_tree(_onto(), synthetic_root=False)
    n = t.n_nodes
    pairs = np.array([[i, j] for i in range(n) for j in range(n) if i != j])
    T = tree_targets(t, pairs)
    enc = BerkovichEncoder(n, dim=max(2, t.max_depth), q=t.q, seed=0)
    enc.fit(pairs, T, epochs=50, lr=0.1, batch=64, seed=0)
    return BerkovichModel(t, enc, lang="en", root="entity")


def test_save_load_roundtrip(tmp_path):
    m = _model()
    sha = m.save(str(tmp_path))
    assert isinstance(sha, str) and len(sha) == 64
    m2 = BerkovichModel.load(str(tmp_path))
    assert m2.tree.ids == m.tree.ids
    assert m2.tree.parent == m.tree.parent
    assert m2.tree.labels == m.tree.labels
    assert np.allclose(m2.encoder.theta, m.encoder.theta)
    assert np.allclose(m2.encoder.level, m.encoder.level)
    assert m2.info()["n_nodes"] == m.tree.n_nodes
    # загруженная модель тоже классифицирует
    assert m2.classify("кошка")


def test_classify_word_and_category():
    m = _model()
    res = m.classify("кошка", level=1)
    assert len(res) == 1
    r = res[0]
    assert r["node"] == "cat"
    assert "кошка" in r["lemmas"]
    assert r["category"] == "animal"           # предок на уровне 1
    assert "животное" in r["category_lemmas"]
    assert len(r["learned_address"]) <= m.encoder.dim


def test_split_balanced_and_merges_exactly():
    """split_into_models -> merge: части покрывают дерево, внутригрупповая d_B точна."""
    m = _model()
    n = m.tree.n_nodes
    parts = m.split_into_models(2)
    assert len(parts) == 2
    merged = BerkovichModel.merge(parts)
    assert merged.tree.n_nodes == n and merged.tree.max_depth == m.tree.max_depth
    off = 1
    for p in parts:
        for a in range(p.tree.n_nodes):
            for b in range(a + 1, p.tree.n_nodes):
                assert merged.hard_distance(off + a, off + b) == pytest.approx(
                    p.encoder.hard_distance(a, b), abs=1e-9)
        off += p.tree.n_nodes


def test_split_requires_enough_branches():
    """k > ветвления корня -> понятная ошибка (один уровень слияния)."""
    m = _model()
    with pytest.raises(ValueError, match="ветвления корня"):
        m.split_into_models(len(m.tree.children[0]) + 1)


def test_merge_rejects_mixed_base():
    m = _model()
    parts = m.split_into_models(2)
    q_other = 5 if int(m.encoder.q) != 5 else 7      # другое простое
    parts[1].encoder.q = q_other                     # базу задаёт энкодер
    with pytest.raises(ValueError, match="одна база"):
        BerkovichModel.merge(parts)


def test_split_and_merge_exact(tmp_path):
    m = _model()
    subs = m.split_into_models(2)
    assert len(subs) == 2
    # каждую под-модель можно провезти через диск
    for g, s in enumerate(subs):
        s.save(str(tmp_path / f"sub{g}"))
    subs = [BerkovichModel.load(str(tmp_path / f"sub{g}")) for g in range(len(subs))]
    merged = BerkovichModel.merge(subs)
    sizes = [s.tree.n_nodes for s in subs]
    assert merged.tree.n_nodes == 1 + sum(sizes) == merged.encoder.n_nodes
    # внутригрупповая d_B сохраняется точно (сдвиг +1 из-за нового корня)
    off = 1
    for g, s in enumerate(subs):
        for a in range(s.tree.n_nodes):
            for b in range(a + 1, s.tree.n_nodes):
                assert merged.hard_distance(off + a, off + b) == pytest.approx(
                    s.encoder.hard_distance(a, b), abs=1e-9)
        off += sizes[g]
    # классификация работает по объединённому дереву
    assert merged.classify("animal") or merged.classify("cat")


def test_place_known_and_inductive_unknown():
    m = _model()
    known = m.place("cat")                      # точная лемма -> узел синсета
    assert known and known[0]["node"] == "cat" and not known[0].get("inductive")
    unknown = m.place("zzzunseen")              # нет в онтологии -> индуктивная позиция
    assert unknown and unknown[0].get("inductive") is True
    assert isinstance(unknown[0]["address"], list)


def test_place_returns_topk_inductive():
    m = _model()
    res = m.place("zzzunseen", k=3)             # top-k ближайших по d_B
    assert len(res) == 3
    assert all(r["inductive"] is True for r in res)


def test_classify_returns_all_senses_of_polysemous_word():
    """Полисемия: слово с двумя синсетами -> classify возвращает ОБА узла."""
    onto = Ontology(
        name="poly",
        node_ids=("entity", "bank_fin", "bank_river", "river"),
        labels={"entity": ("entity",), "bank_fin": ("bank", "financial institution"),
                "bank_river": ("bank", "riverside"), "river": ("river",)},
        parents={"entity": (), "bank_fin": ("entity",), "bank_river": ("entity",),
                 "river": ("entity",)},
    )
    t = build_padic_tree(onto, synthetic_root=False)
    enc = BerkovichEncoder(t.n_nodes, dim=max(2, t.max_depth), q=t.q, seed=0)
    m = BerkovichModel(t, enc, lang="en", root="entity")
    res = m.classify("bank")
    assert len(res) == 2 and {r["node"] for r in res} == {"bank_fin", "bank_river"}
    assert m.classify("river")[0]["node"] == "river"


def test_place_refuses_inductive_when_disabled():
    """allow_inductive=False: новое слово НЕ размещается (индукция хуже majority)."""
    m = _model()
    assert m.place("zzzunseen") and m.place("zzzunseen")[0]["confidence"] == "low"
    assert m.place("zzzunseen", allow_inductive=False) == []


def test_attach_multilingual_enables_lookup(tmp_path):
    """OMW/RU-OMW леммы -> точный lookup (co-location); нормализация '_' -> пробел."""
    onto = Ontology(name="o", node_ids=("00001740", "00015388"),
                    labels={"00001740": ("entity",), "00015388": ("house cat", "animal")},
                    parents={"00001740": (), "00015388": ("00001740",)})
    t = build_padic_tree(onto, synthetic_root=False)
    enc = BerkovichEncoder(t.n_nodes, dim=2, q=t.q, seed=0)
    m = BerkovichModel(t, enc, lang="en", root="00001740")
    tab = tmp_path / "omw-ru.tab"
    tab.write_text("00015388-n\trus:lemma\tживотное\n", encoding="utf-8")
    assert m.attach_multilingual(ru_tab=str(tab)) == 1
    assert m.classify("животное")[0]["node"] == "00015388"      # lookup без индукции
    assert m.find_nodes("house_cat", substring=False)            # '_' ~ пробел
    assert m.place("животное", allow_inductive=False)[0]["node"] == "00015388"


def test_classify_wsd_picks_sense_by_context():
    """Опциональный WSD (Lesk): при context+wsd выбирается один синсет; без них — все."""
    onto = Ontology(
        name="poly",
        node_ids=("entity", "bank_fin", "bank_river", "river"),
        labels={"entity": ("entity",), "bank_fin": ("bank", "financial institution"),
                "bank_river": ("bank", "riverside"), "river": ("river",)},
        parents={"entity": (), "bank_fin": ("entity",), "bank_river": ("entity",),
                 "river": ("entity",)},
    )
    t = build_padic_tree(onto, synthetic_root=False)
    enc = BerkovichEncoder(t.n_nodes, dim=max(2, t.max_depth), q=t.q, seed=0)
    glosses = {"bank_fin": "financial institution that accepts deposits and makes loans",
               "bank_river": "sloping land beside a river or lake"}
    m = BerkovichModel(t, enc, lang="en", root="entity", glosses=glosses)

    every = m.classify("bank")                                  # полисемия: все синсеты
    assert len(every) == 2 and "wsd" not in every[0]

    fin = m.classify("bank", context="a financial institution accepts deposits of money", wsd=True)
    assert len(fin) == 1 and fin[0]["node"] == "bank_fin" and fin[0]["wsd"] == "lesk"

    riv = m.classify("bank", context="we walked on the sloping land beside the lake", wsd=True)
    assert len(riv) == 1 and riv[0]["node"] == "bank_river"

    # без контекста wsd=True не «угадывает»: возвращаются все синсеты
    assert len(m.classify("bank", wsd=True)) == 2
    # через place() для известного слова тоже работает
    assert m.place("bank", context="sloping land beside the lake", wsd=True)[0]["node"] == "bank_river"


def test_nearest_node_recovers_own_address():
    """При θ=адрес, ℓ=глубина ближайший узел по d_B — сам узел (независимо от порядка детей)."""
    m = _model()
    n = m.tree.n_nodes
    theta = np.zeros((n, m.encoder.dim))
    for i in range(n):
        addr = m.tree.address(i)
        theta[i, :len(addr)] = addr
    m.encoder.theta = theta
    m.encoder.level = np.array([float(m.tree.depth(i)) for i in range(n)])
    for i in range(n):
        assert m.nearest_node(theta[i], float(m.tree.depth(i))) == i


def test_gamma_relax_snaps_levels_to_type_ii():
    m = _model()
    m.encoder.level = np.asarray(m.encoder.level) + 0.37
    stats = m.gamma_relax()
    assert np.allclose(m.encoder.level, np.rint(m.encoder.level))
    assert stats["frac_before"] > 0.0 and stats["frac_after"] == 0.0     # всё стало целым
    assert np.isfinite(stats["delta_fit"])                              # цена измерима


def test_load_detects_tamper(tmp_path):
    m = _model()
    m.save(str(tmp_path))
    p = os.path.join(str(tmp_path), "model.npz")
    data = dict(np.load(p, allow_pickle=False))
    data["level"] = np.asarray(data["level"]) + 1.0
    np.savez(p, **data)
    with pytest.raises(ValueError):
        BerkovichModel.load(str(tmp_path))
