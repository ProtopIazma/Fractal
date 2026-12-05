# ==============================================================================
# ФАЙЛ: test_merge_check.py
# НАЗНАЧЕНИЕ: Контроль точности merge: выборка пар (--check-sample) и полный перебор.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""`merge` проверяет внутричастовую точность на выборке пар (быстро) или полностью."""

import argparse
import json
import os

from src.berkovich_encoder import BerkovichEncoder
from src.berkovich_model import BerkovichModel
from src.cli import cmd_merge
from src.ontology_io import Ontology
from src.padic_object import build_padic_tree
from src.parallel import write_manifest

_IDS = ("entity", "animal", "mineral", "cat", "dog", "lion", "iron", "gold", "kitten", "tomcat")
_PAR = {"entity": (), "animal": ("entity",), "mineral": ("entity",),
        "cat": ("animal",), "dog": ("animal",), "lion": ("animal",),
        "iron": ("mineral",), "gold": ("mineral",), "kitten": ("animal",), "tomcat": ("animal",)}


def _model() -> BerkovichModel:
    onto = Ontology(name="w", node_ids=_IDS, labels={k: (k,) for k in _IDS}, parents=_PAR)
    t = build_padic_tree(onto, synthetic_root=False)
    return BerkovichModel(t, BerkovichEncoder(t.n_nodes, dim=max(2, t.max_depth), q=t.q, seed=0),
                          lang="en", root="entity")


def _prepare(tmp_path, k: int = 2):
    """Нарезать модель на k частей + манифест; вернуть каталог частей."""
    parts_dir = str(tmp_path / "work")
    os.makedirs(parts_dir, exist_ok=True)
    parts = _model().split_into_models(k)
    for g, part in enumerate(parts):
        part.save(os.path.join(parts_dir, f"part_{g}"))
    write_manifest(parts_dir, parts)
    return parts_dir, parts


def _merge(parts_dir, out, sample):
    args = argparse.Namespace(parts_dir=parts_dir, out=out, allow_code_mismatch=False,
                              strict=False, check_sample=sample)
    return cmd_merge(args)


def test_merge_sampled_check_is_fast_and_exact(tmp_path, capsys):
    """`--check-sample N` проверяет до N пар на часть и видит точное слияние (Δ≈0)."""
    parts_dir, parts = _prepare(tmp_path, k=2)
    total_pairs = sum(int(p.tree.n_nodes) * (int(p.tree.n_nodes) - 1) // 2 for p in parts)
    sample = 5
    assert total_pairs > sample * len(parts)            # иначе выборка не включится
    out = str(tmp_path / "merged")
    assert _merge(parts_dir, out, sample) == 0
    data = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert sample <= data["checked_pairs"] <= sample * len(parts)
    assert data["check_full"] is False
    assert data["max_abs_delta_dB_intra_part"] < 1e-12
    assert os.path.isfile(os.path.join(out, "model.json"))


def test_merge_full_check(tmp_path, capsys):
    """`--check-sample 0` — полный перебор пар (check_full=true)."""
    parts_dir, parts = _prepare(tmp_path, k=2)
    total_pairs = sum(int(p.tree.n_nodes) * (int(p.tree.n_nodes) - 1) // 2 for p in parts)
    out = str(tmp_path / "merged_full")
    assert _merge(parts_dir, out, 0) == 0
    data = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert data["check_full"] is True
    assert data["checked_pairs"] == total_pairs
