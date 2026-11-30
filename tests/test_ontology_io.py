# ==============================================================================
# ФАЙЛ: test_ontology_io.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Smoke-тесты загрузчиков онтологий (Stage 4): WordNet-текст, RuWordNet-sqlite."""

import hashlib
import sqlite3

import pytest

from src.ontology_io import (
    Ontology,
    load_ruwordnet,
    load_wordnet,
    parse_wordnet_noun,
    sha256_file,
    single_parent,
)

# --- минимальный фрагмент data.noun (существительные) ---
WN = (
    "00002098 03 n 01 physical_entity 0 001 @ 00001740 n 0000 | has physical existence\n"
    "00001740 03 n 01 entity 0 000 | that which is perceived or known\n"
    "    00001740 03 n 01 entity 0 000 | continuation-line (skipped)\n"
)


def test_parse_wordnet_noun_minimal():
    onto = parse_wordnet_noun(WN)
    assert onto.name == "wordnet_noun"
    assert onto.node_ids == ("00001740", "00002098")
    assert onto.labels["00002098"] == ("physical entity",)
    assert onto.parents["00002098"] == ("00001740",)   # '@' -> hypernym
    assert onto.parents["00001740"] == ()
    assert list(onto.edges()) == [("00002098", "00001740")]


def test_ontology_helpers():
    onto = parse_wordnet_noun(WN)
    assert onto.roots() == ("00001740",)
    assert onto.max_arity() == 1
    assert onto.n_nodes == 2
    idx = onto.index()
    assert idx == {"00001740": 0, "00002098": 1}


def test_sha256_file(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    assert sha256_file(str(p)) == hashlib.sha256(b"abc").hexdigest()


def test_load_wordnet_dir(tmp_path):
    (tmp_path / "data.noun").write_text(WN, encoding="utf-8")
    onto = load_wordnet(str(tmp_path))
    assert onto.n_nodes == 2


def _make_ruwordnet_db(path):
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE synset (id TEXT PRIMARY KEY, title TEXT, definition TEXT, part_of_speech TEXT);
        CREATE TABLE sense (id TEXT PRIMARY KEY, name TEXT, lemma TEXT, synset_id TEXT);
        CREATE TABLE hypernym_relation (hyponym_id TEXT, hypernym_id TEXT);
        CREATE TABLE interlingual_index_relation (ruwn_id TEXT, wn_id TEXT);
        """
    )
    conn.executemany("INSERT INTO synset VALUES (?,?,?,?)",
                     [("1-N", "СОБАКА", "", "N"), ("2-N", "ЖИВОТНОЕ", "", "N")])
    conn.executemany("INSERT INTO sense VALUES (?,?,?,?)",
                     [("1-N-1", "СОБАКА", "собака", "1-N"),
                      ("2-N-1", "ЖИВОТНОЕ", "животное", "2-N")])
    conn.execute("INSERT INTO hypernym_relation VALUES ('1-N','2-N')")
    conn.execute("INSERT INTO interlingual_index_relation VALUES ('1-N','02086723-n')")
    conn.commit()
    conn.close()


def test_load_ruwordnet(tmp_path):
    db = str(tmp_path / "ruwordnet.db")
    _make_ruwordnet_db(db)
    onto = load_ruwordnet(db)
    assert onto.name == "ruwordnet"
    assert onto.node_ids == ("1-N", "2-N")
    assert onto.labels["1-N"] == ("собака",)
    assert onto.labels["2-N"] == ("животное",)
    assert onto.parents["1-N"] == ("2-N",)
    assert onto.ili["1-N"] == ("02086723-n",)


def test_single_parent_breaks_cycle():
    chosen = single_parent({"a": ["b"], "b": ["a"], "c": ["b", "a"]})
    assert chosen["a"] == "b"
    assert chosen["b"] is None            # ребро b->a замкнуло бы цикл
    assert chosen["c"] in ("b", "a")
    # без циклов: подъём от любого узла конечен
    for start in chosen:
        seen, v = set(), start
        while v is not None:
            assert v not in seen
            seen.add(v)
            v = chosen[v]


def test_single_parent_deterministic():
    parents = {"x": ["p2", "p1"], "y": ["p1"], "p1": [], "p2": []}
    assert single_parent(parents) == single_parent(parents)


def test_single_parent_picks_first_lexicographic_acyclic_parent():
    """Правило: первый по алфавиту родитель, не замыкающий цикл; остальные гиперонимы отброшены."""
    parents = {"root": (), "x": ("root",), "y": ("root",), "z": ("y", "x")}
    sp = single_parent(parents)
    assert sp["z"] == "x"          # 'x' < 'y' и цикла нет -> выбран x (ребро z->y отброшено)
