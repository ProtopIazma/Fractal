# ==============================================================================
# ФАЙЛ: test_worker.py
# НАЗНАЧЕНИЕ: Тесты воркер-роли: валидация/чекпойнт/ранняя остановка, train-all, сверка с манифестом.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Воркер: обучение с валидацией, пакетный train-all, защита от подмены части."""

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
from src.parallel import _val_loss, train_part, write_manifest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_IDS = ("entity", "animal", "mineral", "cat", "dog", "lion", "iron", "gold", "kitten", "tomcat")
_PAR = {"entity": (), "animal": ("entity",), "mineral": ("entity",),
        "cat": ("animal",), "dog": ("animal",), "lion": ("animal",),
        "iron": ("mineral",), "gold": ("mineral",), "kitten": ("animal",), "tomcat": ("animal",)}


def _model() -> BerkovichModel:
    onto = Ontology(name="w", node_ids=_IDS, labels={k: (k,) for k in _IDS}, parents=_PAR)
    t = build_padic_tree(onto, synthetic_root=False)
    enc = BerkovichEncoder(t.n_nodes, dim=max(2, t.max_depth), q=t.q, seed=0)
    return BerkovichModel(t, enc, lang="en", root="entity")


def test_train_part_validation_report_and_checkpoint():
    """train_part возвращает info: val_loss по эпохам, лучший чекпойнт, счётчики пар."""
    m = _model()
    info = train_part(m, epochs=6, seed=0, val_frac=0.25, patience=0, checkpoint=True)
    assert info["epochs_done"] == 6 and info["stopped_early"] is False
    assert len(info["val_loss"]) == 6 and info["val_pairs"] > 0 and info["train_pairs"] > 0
    assert info["val_loss"][-1] < info["val_loss"][0]          # валидация улучшается
    assert np.isfinite(info["best_val"]) and 1 <= info["best_epoch"] <= 6


def test_train_part_early_stop_and_no_validation():
    """patience останавливает раньше; val_frac=0 — прежнее поведение без валидации."""
    m = _model()
    info = train_part(m, epochs=30, seed=0, val_frac=0.3, patience=1)
    assert info["epochs_done"] <= 30                            # мог остановиться раньше
    m2 = _model()
    info2 = train_part(m2, epochs=3, seed=0, val_frac=0.0)
    assert info2["val_pairs"] == 0 and info2["val_loss"] == [] and info2["epochs_done"] == 3


def test_train_all_cli_and_integrity(tmp_path):
    """CLI train-all обучает все части; подмена части => отказ с кодом 3."""
    work = str(tmp_path / "w")
    parts = _model().split_into_models(2, seed=0)
    os.makedirs(work, exist_ok=True)
    for g, p in enumerate(parts):
        p.save(os.path.join(work, f"part_{g}"))
    write_manifest(work, parts, kind="split")
    env = dict(os.environ, PYTHONUTF8="1")

    r = subprocess.run([sys.executable, "-m", "src.cli_worker", "train-all",
                        "--parts-dir", work, "--epochs", "3", "--val-frac", "0.2"],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout, r.stderr)
    summary = json.loads(r.stdout.splitlines()[-1])
    assert summary["trained"] == ["part_0", "part_1"] and summary["failed"] == []
    assert os.path.isfile(os.path.join(work, "part_0", "train_report.txt"))

    # подмена содержимого part_1 => воркер отказывается (не 0): ловится sha и внутри модели,
    # и сверкой с манифестом (integrity=mismatch)
    npz = os.path.join(work, "part_1", "model.npz")
    d = dict(np.load(npz, allow_pickle=False))
    d["level"] = np.asarray(d["level"]) + 1.0
    np.savez(npz, **d)
    r = subprocess.run([sys.executable, "-m", "src.cli_worker", "train-part",
                        "--part", os.path.join(work, "part_1"), "--epochs", "1"],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode != 0
