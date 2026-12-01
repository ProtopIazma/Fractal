# ==============================================================================
# ФАЙЛ: test_embeddings.py
# НАЗНАЧЕНИЕ: Тесты плагина внешних векторов (WordVectors): формат, нормировка, OOV, покрытие.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты WordVectors (плагин внешних векторов). Без сети: используется временный файл."""

import numpy as np
import pytest

from src.embeddings import WordVectors

_TXT = (
    "cat 1 0 0 0\n"
    "dog 0 1 0 0\n"
    "lion 0 0 1 0\n"
    "cat_x 0 0 0 1\n"
)


def _write(tmp_path, text=_TXT, name="v.txt"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_load_normalizes_and_lowercases(tmp_path):
    wv = WordVectors().load(_write(tmp_path))
    assert wv.dim == 4 and len(wv.index) == 4
    v = wv.vector("CAT")
    assert v is not None and v.shape == (4,)
    assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-6)
    assert wv.has("cat_x") and not wv.has("zzz")
    assert wv.vector("zzz") is None
    assert wv.coverage(["cat", "dog", "zzz"]) == pytest.approx(2 / 3)


def test_missing_or_broken_file_is_safe(tmp_path):
    assert WordVectors().load(str(tmp_path / "nope.txt")).dim == 0
    assert WordVectors().vector("cat") is None            # не загружено -> None
    broken = _write(tmp_path, "onlyword\n\n1 2 3\n", name="b.txt")
    wv = WordVectors().load(broken)
    # строка без вектора отброшена; «1 2 3» -> слово «1» с dim=2
    assert wv.dim == 2 and wv.vector("1") is not None


def test_dim_filter_skips_other_sizes(tmp_path):
    txt = "a 1 0\nb 1 0 0 0\nc 0 1\n"
    wv = WordVectors(dim=2).load(_write(tmp_path, txt, name="d.txt"))
    assert set(wv.index) == {"a", "c"} and wv.dim == 2
