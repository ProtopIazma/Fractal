# ==============================================================================
# ФАЙЛ: test_parallel_cycle.py
# НАЗНАЧЕНИЕ: Интеграционный тест параллельного цикла (split → train-part → merge → …).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковичи.
# ==============================================================================
"""Полный цикл «параллельно → слить → снова разделить → параллельно» через продуктовый слой.

Проверяется:
  * часть самодостаточна: обучается **в отдельном процессе** (CLI ``src.cli train-part``)
    без онтологии и без ``data/``;
  * слияние **точно** внутри частей (``max|Δd_B| ≈ 1e-16``);
  * манифест ловит подмену файла части и другую версию кода;
  * цикл **повторяем**: слитую модель можно снова разбить и слить.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from src.berkovich_encoder import BerkovichEncoder
from src.berkovich_model import BerkovichModel
from src.ontology_io import Ontology
from src.padic_object import build_padic_tree
from src.parallel import (MANIFEST_NAME, train_part, update_manifest_entry, verify_manifest,
                          write_manifest)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _onto():
    ids = ("entity", "animal", "mineral", "cat", "dog", "lion", "iron", "gold", "quartz", "silver")
    par = {"entity": (), "animal": ("entity",), "mineral": ("entity",),
           "cat": ("animal",), "dog": ("animal",), "lion": ("animal",),
           "iron": ("mineral",), "gold": ("mineral",), "quartz": ("mineral",),
           "silver": ("mineral",)}
    return Ontology(name="t", node_ids=ids, labels={k: (k,) for k in ids}, parents=par)


def _model():
    t = build_padic_tree(_onto(), synthetic_root=False)
    enc = BerkovichEncoder(t.n_nodes, dim=max(2, t.max_depth), q=t.q, seed=0)
    return BerkovichModel(t, enc, lang="en", root="entity")


def _split_to(directory, model, k=2):
    """Нарезать модель, сохранить части и манифест (роль мастера)."""
    parts = model.split_into_models(k, seed=0)
    for g, p in enumerate(parts):
        p.save(os.path.join(str(directory), f"part_{g}"))
    write_manifest(str(directory), parts, kind="split")
    return parts


def _merge_from(directory):
    """Проверить манифест, загрузить части и слить (роль мастера)."""
    man = verify_manifest(str(directory))
    parts = [BerkovichModel.load(os.path.join(str(directory), e["path"]), strict=True)
             for e in man["parts"]]
    return BerkovichModel.merge(parts), parts


def _intra_exact(merged, parts) -> float:
    """max|Δd_B| внутри частей между слитой моделью и исходными частями."""
    dev, off = 0.0, 1
    for p in parts:
        for a in range(p.tree.n_nodes):
            for b in range(a + 1, p.tree.n_nodes):
                dev = max(dev, abs(merged.hard_distance(off + a, off + b)
                                   - p.encoder.hard_distance(a, b)))
        off += p.tree.n_nodes
    return dev


def test_cycle_split_train_merge_resplit_merge(tmp_path):
    d1 = str(tmp_path / "w1")
    _split_to(d1, _model(), k=2)                     # k <= ветвления корня (здесь 2)

    # ВОРКЕР в ОТДЕЛЬНОМ процессе: обучает часть без онтологии и без data/
    env = dict(os.environ, PYTHONUTF8="1")
    r = subprocess.run([sys.executable, "-m", "src.cli", "train-part",
                        "--part", os.path.join(d1, "part_0"), "--epochs", "3"],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert json.loads(r.stdout.splitlines()[-1])["n_nodes"] > 0

    # остальные части — «на других машинах» (тот же код, но отдельные вызовы)
    for g in (1,):
        pm = BerkovichModel.load(os.path.join(d1, f"part_{g}"), strict=True)
        train_part(pm, epochs=3, route_weight=0.5, seed=g)
        pm.save(os.path.join(d1, f"part_{g}"))
        update_manifest_entry(d1, f"part_{g}")

    merged, parts = _merge_from(d1)
    assert merged.tree.n_nodes == 1 + sum(p.tree.n_nodes for p in parts)
    assert _intra_exact(merged, parts) < 1e-12        # слияние точно внутри частей

    # ПОВТОРНЫЙ цикл: слитую модель снова делим и сливаем
    d2 = str(tmp_path / "w2")
    p2 = _split_to(d2, merged, k=2)
    for g, _ in enumerate(p2):
        pm = BerkovichModel.load(os.path.join(d2, f"part_{g}"), strict=True)
        train_part(pm, epochs=2, seed=g)
        pm.save(os.path.join(d2, f"part_{g}"))
        update_manifest_entry(d2, f"part_{g}")
    merged2, parts2 = _merge_from(d2)
    assert merged2.tree.n_nodes == 1 + sum(p.tree.n_nodes for p in parts2)


def test_manifest_detects_tampered_part(tmp_path):
    d = str(tmp_path / "w")
    _split_to(d, _model(), k=2)
    verify_manifest(d)                                        # до подмены — всё сходится
    npz = os.path.join(d, "part_0", "model.npz")
    data = dict(np.load(npz, allow_pickle=False))
    data["level"] = np.asarray(data["level"]) + 1.0            # подмена содержимого части
    np.savez(npz, **data)
    with pytest.raises(ValueError, match="sha256"):
        verify_manifest(d)


def test_manifest_detects_code_version_mismatch(tmp_path):
    d = str(tmp_path / "w")
    _split_to(d, _model(), k=2)
    path = os.path.join(d, MANIFEST_NAME)
    with open(path, encoding="utf-8") as fh:
        man = json.load(fh)
    man["code_version"] = "deadbeefdeadbeef"                  # «части обучены другой версией»
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False)
    with pytest.raises(ValueError, match="code_version"):
        verify_manifest(d)
