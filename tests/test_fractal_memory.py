# ==============================================================================
# ФАЙЛ: test_fractal_memory.py
# НАЗНАЧЕНИЕ: Тесты ассоциативной памяти фраз (запись в G + чтение по d_p / суперпозиция).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``fractal_memory``: точное/ролевое чтение, коллизия суперпозиции, синонимы."""

from src.fractal_features import ConceptFeatures
from src.fractal_memory import FractalMemory
from src.phrase_vector import PhraseLayout

_FEATS = {
    "cat":   ["entity", "animal", "feline"],
    "kitty": ["entity", "animal", "feline"],          # синоним cat
    "dog":   ["entity", "animal", "canine"],
    "wolf":  ["entity", "animal", "canine", "wild"],
    "see":   ["action", "perception"],
    "run":   ["action", "motion"],
}

_S1 = {"pred": "see", "agent": "cat", "patient": "dog"}
_S2 = {"pred": "see", "agent": "dog", "patient": "cat"}
_S3 = {"pred": "run", "agent": "cat"}


def _mem():
    L = PhraseLayout(ConceptFeatures(_FEATS))
    return FractalMemory(L)


def test_exact_recall():
    m = _mem()
    m.remember(_S1, "s1")
    m.remember(_S2, "s2")
    assert len(m) == 2
    lab, d = m.recall(_S1)[0]
    assert lab == "s1" and d == 0.0


def test_synonym_recall_zero():
    m = _mem()
    m.remember(_S1, "s1")
    lab, d = m.recall({"pred": "see", "agent": "kitty", "patient": "dog"})[0]
    assert lab == "s1" and d == 0.0                    # синоним -> тот же вектор


def test_role_aware_vs_superposition():
    """Ролевое чтение различает перестановку, суперпозиция (мешок) — нет."""
    m = _mem()
    m.remember(_S1, "s1")
    m.remember(_S2, "s2")
    assert m.recall(_S2)[0][0] == "s2"                 # роли: правильно
    # суперпозиция: у S1 и S2 одинаковый мешок -> расстояния совпадают (коллизия)
    s1, s2 = m.recall_superposition(_S2, k=2)
    assert s1[1] == s2[1] and {s1[0], s2[0]} == {"s1", "s2"}


def test_partial_query_ranks_shared():
    m = _mem()
    m.remember(_S1, "s1")
    m.remember(_S3, "s3")
    # запрос только с pred+agent -> обе фразы делят agent=cat; ближайшая по роли
    lab, d = m.recall({"pred": "see", "agent": "cat"})[0]
    assert lab == "s1"
    assert m.recall({"pred": "run", "agent": "cat"})[0][0] == "s3"


def test_stats_and_growth():
    m = _mem()
    for i, s in enumerate((_S1, _S2, _S3)):
        m.remember(s, f"p{i}")
    st = m.stats()
    assert st["n_phrases"] == 3 and st["n_forms"] > 0 and st["q"] == m.layout.q


def test_recall_exact_first_under_underflow():
    """Ранжирование по ``v_q``: точное совпадение первое даже при float-underflow далёкой пары."""
    feats = {f"w{i}": [f"f{i}"] for i in range(200)}
    feats["cat"] = [f"f{i}" for i in range(180)]          # длинный общий префикс
    feats["dog"] = [f"f{i}" for i in range(180)] + ["zz"]  # различие в глубоком разряде
    feats["see"] = ["act"]
    L = PhraseLayout(ConceptFeatures(feats))
    m = FractalMemory(L)
    m.remember({"pred": "see", "agent": "dog"}, "dog")    # индекс 0
    m.remember({"pred": "see", "agent": "cat"}, "cat")    # индекс 1
    assert m.recall({"pred": "see", "agent": "cat"})[0][0] == "cat"


def test_split_merge_exact_decomposition():
    """split/merge: части независимы, слияние восстанавливает всё, поиск по группе == в части."""
    L = PhraseLayout(ConceptFeatures(_FEATS))
    m = FractalMemory(L)
    for i, s in enumerate((_S1, _S2, _S3)):
        m.remember(s, f"p{i}")
    parts = m.split(3, seed=0)
    assert sum(len(p) for p in parts) == 3
    for g, p in enumerate(parts):
        assert p.gv is not None and len(p) == 1
        assert p.recall(p._slots[0], k=1)[0][0] == p._labels[0]     # поиск внутри части
    merged = FractalMemory.merge(parts)
    assert len(merged) == 3
    for g, p in enumerate(parts):                                    # точная декомпозиция
        assert merged.recall(p._slots[0], k=1, group=g)[0][0] == p._labels[0]
    assert merged.recall(_S1, k=1)[0][0] == "p0"                     # и без фильтра точное находится


def test_memory_save_load(tmp_path):
    L = PhraseLayout(ConceptFeatures(_FEATS))
    m = FractalMemory(L)
    for i, s in enumerate((_S1, _S2, _S3)):
        m.remember(s, f"p{i}")
    p = str(tmp_path / "mem.json")
    sha = m.save(p)
    assert len(sha) == 64
    m2 = FractalMemory.load(p)
    assert len(m2) == 3
    assert m2.recall(_S1, k=1)[0][0] == "p0"                         # поиск работает после загрузки
    assert m2.recall(_S3, k=1)[0][0] == "p2"
