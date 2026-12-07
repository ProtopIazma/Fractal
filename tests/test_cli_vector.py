# ==============================================================================
# ФАЙЛ: test_cli_vector.py
# НАЗНАЧЕНИЕ: Тесты CLI векторного слоя: регистрация подкоманд + smoke (build/sentence/remember/recall).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Smoke-тесты CLI векторного слоя (``fractal-ai vector-*``)."""

import os

import pytest

from src.cli import build_parser, main

_WN_VERB = os.path.join("data", "wordnet", "data.verb")


def test_cli_vector_commands_registered():
    ap = build_parser()
    assert ap.parse_args(["vector-build", "--out", "x"]).func.__name__ == "cmd_vector_build"
    assert ap.parse_args(["vector-sentence", "--model", "x", "--tokens", "a b"]).func.__name__ \
        == "cmd_vector_sentence"
    assert ap.parse_args(["vector-remember", "--model", "x", "--tokens", "a b"]).func.__name__ \
        == "cmd_vector_remember"
    assert ap.parse_args(["vector-recall", "--model", "x", "--tokens", "a b", "--k", "2"]).func \
        .__name__ == "cmd_vector_recall"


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
