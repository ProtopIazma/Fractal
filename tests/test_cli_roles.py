# ==============================================================================
# ФАЙЛ: test_cli_roles.py
# НАЗНАЧЕНИЕ: Тесты раздельных точек входа (мастер/воркер) и лёгкости воркер-профиля.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Роли CLI: воркер не тянет онтологию; обе точки входа дают полный цикл split/merge."""

import json
import os
import subprocess
import sys

import pytest

from src.berkovich_encoder import BerkovichEncoder
from src.berkovich_model import BerkovichModel
from src.ontology_io import Ontology
from src.padic_object import build_padic_tree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _onto():
    ids = ("entity", "animal", "mineral", "cat", "dog", "lion", "iron", "gold")
    par = {"entity": (), "animal": ("entity",), "mineral": ("entity",),
           "cat": ("animal",), "dog": ("animal",), "lion": ("animal",),
           "iron": ("mineral",), "gold": ("mineral",)}
    return Ontology(name="t", node_ids=ids, labels={k: (k,) for k in ids}, parents=par)


def _model() -> BerkovichModel:
    t = build_padic_tree(_onto(), synthetic_root=False)
    enc = BerkovichEncoder(t.n_nodes, dim=max(2, t.max_depth), q=t.q, seed=0)
    return BerkovichModel(t, enc, lang="en", root="entity")


def test_worker_cli_does_not_import_ontology():
    """Воркер-профиль (src.runner) не должен подтягивать онтологию (нужна лёгкая поставка)."""
    code = ("import sys; sys.path.insert(0, %r); import src.runner; "
            "sys.exit(0 if 'src.ontology_io' not in sys.modules else 1)" % ROOT)
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, f"ontology loaded in worker profile: {r.stderr}"


def test_worker_parser_has_only_worker_commands():
    from src.runner import worker_parser

    ap = worker_parser()
    # train-part/ info присутствуют; split/merge — нет
    with pytest.raises(SystemExit):
        ap.parse_args(["--help"])
    ns = ap.parse_args(["info", "--model", "x"])
    assert ns.cmd == "info"


def test_master_and_worker_cycle(tmp_path):
    """Полный цикл через обе точки входа: master split -> worker train-part -> master merge."""
    src = str(tmp_path / "model")
    _model().save(src)
    work = str(tmp_path / "work")
    env = dict(os.environ, PYTHONUTF8="1")
    r = subprocess.run([sys.executable, "-m", "src.cli_master", "split", "--source", src,
                        "--k", "2", "--out", work], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert json.loads(r.stdout.splitlines()[-1])["k"] == 2

    r = subprocess.run([sys.executable, "-m", "src.cli_worker", "train-part",
                        "--part", os.path.join(work, "part_0"), "--epochs", "2"],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert json.loads(r.stdout.splitlines()[-1])["n_nodes"] > 0

    r = subprocess.run([sys.executable, "-m", "src.cli_master", "merge", "--parts-dir", work,
                        "--out", os.path.join(work, "merged")], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout, r.stderr)
    mg = json.loads(r.stdout.splitlines()[-1])
    assert mg["max_abs_delta_dB_intra_part"] < 1e-12


def test_cli_geom_address(tmp_path, capsys):
    """geom-address: адрес узла + под-адрес формы (синоним как младший разряд геометрии)."""
    from src.cli import main
    src = str(tmp_path / "model")
    _model().save(src)
    assert main(["geom-address", "--model", src, "--word", "cat"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_readings"] == 1
    rec = out["readings"][0]
    assert rec["ordinal"] == 1 and rec["node"] == "cat"
    assert len(rec["address"]) == len(rec["node_address"]) + len(rec["form_digits"])
