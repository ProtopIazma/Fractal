# ==============================================================================
# ФАЙЛ: test_cli_vector.py
# НАЗНАЧЕНИЕ: Тесты CLI векторного слоя: регистрация подкоманд + smoke (build/sentence/remember/recall).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Smoke-тесты CLI векторного слоя (``fractal-ai vector-*``)."""

import json
import os

import pytest

from src.cli import build_parser, main

_WN_VERB = os.path.join("data", "wordnet", "data.verb")
_OMW = os.path.join("data", "omw-1.4.zip")
_RU_TAB = os.path.join("data", "omw-ru.tab")


def test_cli_vector_commands_registered():
    ap = build_parser()
    assert ap.parse_args(["vector-build", "--out", "x"]).func.__name__ == "cmd_vector_build"
    assert ap.parse_args(["vector-sentence", "--model", "x", "--tokens", "a b"]).func.__name__ \
        == "cmd_vector_sentence"
    assert ap.parse_args(["vector-remember", "--model", "x", "--tokens", "a b"]).func.__name__ \
        == "cmd_vector_remember"
    assert ap.parse_args(["vector-recall", "--model", "x", "--tokens", "a b", "--k", "2"]).func \
        .__name__ == "cmd_vector_recall"
    assert ap.parse_args(["vector-address", "--model", "x", "--word", "cat"]).func.__name__ \
        == "cmd_vector_address"


@pytest.mark.skipif(not os.path.exists(_WN_VERB), reason="нет data/wordnet (multi-POS)")
def test_cli_vector_smoke(tmp_path, capsys):
    d = str(tmp_path / "v")
    assert main(["vector-build", "--lang", "en", "--words", "dog,cat,bird",
                 "--verbs", "see", "--adjs", "big", "--out", d]) == 0
    capsys.readouterr()
    assert os.path.exists(os.path.join(d, "vector.json"))

    assert main(["vector-remember", "--model", d, "--tokens", "dog see cat", "--label", "s0"]) == 0
    capsys.readouterr()

    assert main(["vector-recall", "--model", d, "--tokens", "dog see cat"]) == 0
    assert '"s0"' in capsys.readouterr().out                     # нашли записанное по ролям

    assert main(["vector-sentence", "--model", d, "--tokens", "dog see cat with bird", "--cues", "en"]) == 0
    assert '"instrument"' in capsys.readouterr().out             # доп. роль из предлога
    assert main(["vector-address", "--model", d, "--word", "dog"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["known"] and out["form_subaddress"] == "form:dog"
    assert out["n_senses"] == 1 and out["readings"][0]["form"] == "dog#1"




@pytest.mark.skipif(not (os.path.exists(_OMW) or os.path.exists(_RU_TAB)),
                    reason="нет OMW/RU-OMW (мультиязычные алиасы)")
def test_cli_vector_multilingual(tmp_path, capsys):
    """--multilingual добавляет алиасы (число слов растёт; co-location работает)."""
    d1, d2 = str(tmp_path / "plain"), str(tmp_path / "ml")
    base = ["vector-build", "--lang", "en", "--words", "cat,dog,bird", "--verbs", "see"]
    assert main(base + ["--out", d1]) == 0
    w1 = json.loads(capsys.readouterr().out)["info"]["words"]
    assert main(base + ["--multilingual", "--out", d2]) == 0
    w2 = json.loads(capsys.readouterr().out)["info"]["words"]
    assert w2 > w1                                              # алиасы привязались
