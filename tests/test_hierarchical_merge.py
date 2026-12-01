# ==============================================================================
# ФАЙЛ: test_hierarchical_merge.py
# НАЗНАЧЕНИЕ: Иерархический split/merge: k > ветвления корня, план, точность внутри частей.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Иерархическое разбиение ``hierarchical_split`` и слияние ``merge_by_plan``.

Проверяется:
  * при ``k`` больше ветвления корня части строятся вглубь (дерево раскрывается), а ``k``
    достигается РОВНО (вплоть до ``max_parts``); сверх максимума — понятная ошибка;
  * слияние по плану точное ВНУТРИ частей (``max|Δd_B| ≈ 1e-16``), сохраняет все исходные id;
  * леммы/глоссы свежих (внутренних) узлов переносятся планом ⇒ ``classify``/``find_nodes``
    находят такие слова (не «теряют» узлы и не путают с подстрокой);
  * план пишется в манифест и читается обратно; полный цикл работает через CLI.
"""

import json
import os
import subprocess
import sys

import pytest

from src.berkovich_encoder import BerkovichEncoder
from src.berkovich_model import BerkovichModel
from src.ontology_io import Ontology
from src.padic_object import build_padic_tree
from src.parallel import (hierarchical_split, merge_by_plan, train_part,
                          verify_manifest, write_manifest)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# дерево глубины 3: entity -> {animal, mineral}; animal -> {cat, dog, lion}; cat -> {kitten, tomcat}.
# arity(root)=2, max_parts(root)=8 (между уровнями предки становятся свежими, частью быть не могут).
_IDS = ("entity", "animal", "mineral", "cat", "dog", "lion",
        "iron", "gold", "quartz", "silver", "kitten", "tomcat")
_PAR = {"entity": (), "animal": ("entity",), "mineral": ("entity",),
        "cat": ("animal",), "dog": ("animal",), "lion": ("animal",),
        "iron": ("mineral",), "gold": ("mineral",), "quartz": ("mineral",), "silver": ("mineral",),
        "kitten": ("cat",), "tomcat": ("cat",)}
_MAX_PARTS = 8


def _model(with_glosses: bool = False) -> BerkovichModel:
    onto = Ontology(name="deep", node_ids=_IDS, labels={k: (k,) for k in _IDS}, parents=_PAR)
    t = build_padic_tree(onto, synthetic_root=False)
    enc = BerkovichEncoder(t.n_nodes, dim=max(2, t.max_depth), q=t.q, seed=0)
    glosses = {nid: f"gloss of {nid}" for nid in _IDS} if with_glosses else None
    return BerkovichModel(t, enc, lang="en", root="entity", glosses=glosses)


def _parts_dict(parts):
    return {f"part_{g}": p for g, p in enumerate(parts)}


def _intra_exact(merged: BerkovichModel, parts) -> float:
    """max|Δd_B| внутри частей между слитой моделью и исходными частями (по id узлов)."""
    idx = merged.tree.index()
    dev = 0.0
    for p in parts:
        for a in range(p.tree.n_nodes):
            ia = idx[p.tree.ids[a]]
            for b in range(a + 1, p.tree.n_nodes):
                dev = max(dev, abs(merged.hard_distance(ia, idx[p.tree.ids[b]])
                                   - p.encoder.hard_distance(a, b)))
    return dev


def test_split_hits_exact_k_beyond_root_arity():
    """k > ветвления корня достигается ровно (1..max_parts)."""
    m = _model()
    assert len(m.tree.children[0]) == 2                # arity(root)
    for k in range(1, _MAX_PARTS + 1):
        parts, plan = hierarchical_split(m, k)
        assert len(parts) == k
        assert plan["kind"] == "hierarchical" and plan["k"] == k


def test_split_rejects_k_beyond_max_parts():
    """k > max_parts -> понятная ошибка (предок-узел не может стать частью)."""
    m = _model()
    with pytest.raises(ValueError, match="максимум"):
        hierarchical_split(m, _MAX_PARTS + 1)


def test_hierarchical_merge_preserves_ids_and_intra_exact():
    """Слияние по плану: все исходные id на месте; d_B внутри частей точна (~1e-16)."""
    m = _model()
    parts, plan = hierarchical_split(m, 5)
    for g, p in enumerate(parts):
        train_part(p, epochs=3, seed=g)
    merged = merge_by_plan(plan, _parts_dict(parts))
    assert set(_IDS).issubset(set(merged.tree.ids))
    assert merged.tree.q == m.tree.q
    assert _intra_exact(merged, parts) < 1e-12


def test_hierarchical_merge_keeps_backbone_labels_and_gloss():
    """Свежие (внутренние) узлы сохраняют леммы/глоссу ⇒ classify находит их по имени."""
    m = _model(with_glosses=True)
    parts, plan = hierarchical_split(m, 5)
    merged = merge_by_plan(plan, _parts_dict(parts))
    # 'animal' и 'cat' — внутренние («позвоночник»): без переноса подписей они бы «пропали»
    assert merged.find_nodes("animal", substring=False)
    assert merged.find_nodes("cat", substring=False)             # не путать с подстрокой 'tomcat'
    assert merged.classify("animal")[0]["node"] == "animal"
    assert any(v for v in merged.glosses.values())               # глосса перенесена


def test_hierarchical_manifest_plan_roundtrip(tmp_path):
    """План в манифесте: запись -> verify_manifest -> merge_by_plan; точность внутри частей."""
    d = str(tmp_path / "w")
    m = _model()
    parts, plan = hierarchical_split(m, 4)
    os.makedirs(d, exist_ok=True)
    for g, p in enumerate(parts):
        p.save(os.path.join(d, f"part_{g}"))
    write_manifest(d, parts, kind="hierarchical", plan=plan)
    man = verify_manifest(d)
    assert man["plan"]["kind"] == "hierarchical" and man["kind"] == "hierarchical"
    loaded = {e["path"]: BerkovichModel.load(os.path.join(d, e["path"]), strict=True)
              for e in man["parts"]}
    merged = merge_by_plan(man["plan"], loaded)
    assert set(_IDS).issubset(set(merged.tree.ids))
    assert _intra_exact(merged, [loaded[e["path"]] for e in man["parts"]]) < 1e-12


def test_hierarchical_cli_end_to_end(tmp_path):
    """CLI: split --hierarchical --k 5 (> arity 2) -> merge; точность внутри частей."""
    d = str(tmp_path / "w")
    src = str(tmp_path / "src")
    _model().save(src)
    env = dict(os.environ, PYTHONUTF8="1")
    r = subprocess.run([sys.executable, "-m", "src.cli", "split", "--source", src,
                        "--k", "5", "--hierarchical", "--out", d],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout, r.stderr)
    out = json.loads(r.stdout.splitlines()[-1])
    assert out["k"] == 5 and out["hierarchical"] is True
    assert sorted(out["sizes"]) == [1, 1, 3, 3, 3]
    r = subprocess.run([sys.executable, "-m", "src.cli", "merge", "--parts-dir", d,
                        "--out", os.path.join(d, "merged")],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout, r.stderr)
    mg = json.loads(r.stdout.splitlines()[-1])
    assert mg["hierarchical"] is True
    assert mg["max_abs_delta_dB_intra_part"] < 1e-12
    assert mg["info"]["n_nodes"] >= len(_IDS)