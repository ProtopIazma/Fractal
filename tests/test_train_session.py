# ==============================================================================
# ФАЙЛ: test_train_session.py
# НАЗНАЧЕНИЕ: Тесты сессии обучения: пауза, продолжение, автосохранение, состояние.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Пауза/продолжение обучения части: прогресс не теряется, результат не ухудшается."""

import json
import os

import numpy as np
import pytest

from src.berkovich_encoder import BerkovichEncoder
from src.berkovich_model import BerkovichModel
from src.ontology_io import Ontology
from src.padic_object import build_padic_tree
from src.parallel import _val_loss, train_part
from src.train_session import BEST_NAME, STATE_NAME, clear_state, train_session

_IDS = ("entity", "animal", "mineral", "cat", "dog", "lion", "iron", "gold", "kitten", "tomcat")
_PAR = {"entity": (), "animal": ("entity",), "mineral": ("entity",),
        "cat": ("animal",), "dog": ("animal",), "lion": ("animal",),
        "iron": ("mineral",), "gold": ("mineral",), "kitten": ("animal",), "tomcat": ("animal",)}


def _model() -> BerkovichModel:
    onto = Ontology(name="w", node_ids=_IDS, labels={k: (k,) for k in _IDS}, parents=_PAR)
    t = build_padic_tree(onto, synthetic_root=False)
    enc = BerkovichEncoder(t.n_nodes, dim=max(2, t.max_depth), q=t.q, seed=0)
    return BerkovichModel(t, enc, lang="en", root="entity")


def test_session_pause_then_resume(tmp_path):
    """Пауза сохраняет прогресс и состояние; повторный запуск продолжает с того же места."""
    part = str(tmp_path / "part_0")
    m = _model()
    m.save(part)

    calls = {"n": 0}

    def stop_after_two():
        calls["n"] += 1
        return calls["n"] > 2                      # пауза после 2-й эпохи

    info = train_session(m, epochs=6, seed=0, val_frac=0.3, part_dir=part,
                         save_every=1, should_stop=stop_after_two)
    assert info["paused"] is True
    assert info["total_epoch"] == 2 and info["epochs_done"] == 2
    assert os.path.isfile(os.path.join(part, STATE_NAME))
    state = json.loads(open(os.path.join(part, STATE_NAME), encoding="utf-8").read())
    assert state["epoch"] == 2 and state["part"] == "part_0"
    assert os.path.isfile(os.path.join(part, "model.npz"))

    m2 = BerkovichModel.load(part)
    info2 = train_session(m2, epochs=3, seed=0, val_frac=0.3, part_dir=part, save_every=1)
    assert info2["paused"] is False
    assert info2["resumed_from"] == 2 and info2["total_epoch"] == 5
    state2 = json.loads(open(os.path.join(part, STATE_NAME), encoding="utf-8").read())
    assert state2["epoch"] == 5


def test_session_autosave_creates_state_and_best(tmp_path):
    """Автосохранение каждые N эпох + файл лучших весов при включённом чекпойнте."""
    part = str(tmp_path / "part_0")
    m = _model()
    m.save(part)
    info = train_session(m, epochs=2, seed=0, val_frac=0.3, part_dir=part, save_every=1)
    assert info["epochs_done"] == 2 and info["paused"] is False
    assert os.path.isfile(os.path.join(part, STATE_NAME))
    assert os.path.isfile(os.path.join(part, BEST_NAME))

    clear_state(part)                              # сброс прогресса удаляет оба файла
    assert not os.path.isfile(os.path.join(part, STATE_NAME))
    assert not os.path.isfile(os.path.join(part, BEST_NAME))


def test_session_checkpoint_does_not_worsen_quality(tmp_path):
    """Чекпойнт не может сделать часть хуже, чем она была до запуска (базовый val учтён)."""
    part = str(tmp_path / "part_0")
    m = _model()
    m.save(part)
    # сначала нормально обучаем часть
    train_session(m, epochs=6, seed=0, val_frac=0.3, part_dir=part)
    m2 = BerkovichModel.load(part)
    base = _val_loss(m2, *_val_data(m2))
    # затем «вредный» прогон: большой lr и одна эпоха — без базовой точки стало бы хуже
    info = train_session(m2, epochs=1, seed=0, val_frac=0.3, lr=2.0, part_dir=part)
    after = _val_loss(m2, *_val_data(m2))
    assert after <= base + 1e-9, (after, base)
    assert info["best_val"] <= base + 1e-9


def _val_data(model):
    """Те же val-пары, что строит сессия (для независимой проверки качества)."""
    from src.train_session import prepare_data
    data = prepare_data(model, seed=0, sample=20000, val_frac=0.3, route_weight=0.0)
    return data["val_pairs"], data["val_targets"]


def test_write_report_creates_file(tmp_path):
    """Отчёт ``train_report.txt`` пишется одинаково для GUI и CLI."""
    from src.train_session import write_report

    part = str(tmp_path / "part_0")
    os.makedirs(part)
    info = {"epochs_requested": 2, "epochs_done": 2, "stopped_early": False, "paused": False,
            "total_epoch": 2, "resumed_from": 0, "train_pairs": 10, "val_pairs": 3,
            "best_val": 0.5, "best_epoch": 2, "loss": [1.0, 0.5], "val_loss": [0.9, 0.5]}
    path = write_report(part, info, val_frac=0.3, patience=2, checkpoint=True)
    text = open(path, encoding="utf-8").read()
    assert "epochs" in text and "0.500000" in text and "val_frac=0.3" in text
    assert "paused=False" in text and "0.9000" in text


def test_session_matches_train_part_without_pause():
    """Без паузы и каталога сессия повторяет ``train_part`` шаг-в-шаг."""
    m1, m2 = _model(), _model()
    ref = train_part(m1, epochs=3, seed=0, val_frac=0.3, checkpoint=True)
    got = train_session(m2, epochs=3, seed=0, val_frac=0.3, checkpoint=True)
    assert got["epochs_done"] == ref["epochs_done"] == 3
    assert np.allclose(got["train_loss"], ref["train_loss"], rtol=1e-12, atol=1e-12)
    assert np.allclose(got["val_loss"], ref["val_loss"], rtol=1e-12, atol=1e-12)
    assert np.allclose(m1.encoder.theta, m2.encoder.theta, rtol=1e-12, atol=1e-12)
    assert np.allclose(m1.encoder.level, m2.encoder.level, rtol=1e-12, atol=1e-12)
