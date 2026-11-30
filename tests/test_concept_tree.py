# ==============================================================================
# ФАЙЛ: test_concept_tree.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Тесты p-адического дерева понятий (Stage 4, Фаза 1)."""

import numpy as np
import pytest

from src.concept_tree import (
    ConceptTree,
    add_child,
    address,
    ancestor_at_level,
    build_tree,
    d_p,
    d_p_via_ultrametric,
    depth,
    example_taxonomy,
    find_word,
    is_ancestor,
    lca_node,
    leaves,
    lookup,
    path_to_root,
    truncate_address,
)

T = example_taxonomy()          # p = 2, 16 узлов
CAT, LION, DOG, SPARROW, NUMBER = 10, 11, 12, 14, 5


# ---- структура ----

def test_build_structure():
    assert T.p == 2
    assert T.n_nodes == 16
    assert T.max_depth == 5
    assert int(T.level[0]) == 0
    assert int(T.parent[0]) == -1
    assert list(T.children[0]) == [1, 2]
    assert sorted(leaves(T).tolist()) == [4, 5, 10, 11, 12, 13, 14, 15]
    assert depth(T, CAT) == 5
    assert path_to_root(T, CAT) == [CAT, 8, 6, 3, 1, 0]


# ---- d_p ----

def test_example_d_p_values():
    assert d_p(T, CAT, CAT) == 0.0
    assert d_p(T, CAT, LION) == pytest.approx(2 ** -4)     # LCA = felid (глубина 4)
    assert d_p(T, CAT, DOG) == pytest.approx(2 ** -3)      # LCA = mammal (3)
    assert d_p(T, CAT, SPARROW) == pytest.approx(2 ** -2)  # LCA = animal (2)
    assert d_p(T, CAT, NUMBER) == pytest.approx(1.0)       # LCA = entity (0)
    assert d_p(T, CAT, LION) == d_p(T, LION, CAT)          # симметрия


def test_ultrametric_axioms():
    nodes = list(range(T.n_nodes))
    for a in nodes:
        for b in nodes:
            assert d_p(T, a, b) == d_p(T, b, a)
    for a in nodes:
        for b in nodes:
            for c in nodes:
                assert d_p(T, a, b) <= max(d_p(T, a, c), d_p(T, c, b)) + 1e-12


def test_lca_node_and_is_ancestor():
    assert lca_node(T, CAT, LION) == 8
    assert lca_node(T, CAT, DOG) == 6
    assert is_ancestor(T, 3, CAT) and is_ancestor(T, CAT, CAT)
    assert not is_ancestor(T, CAT, 3)


# ---- адрес и усечение ----

def test_address_and_lookup_roundtrip():
    assert address(T, 0).size == 0
    for v in range(T.n_nodes):
        assert lookup(T, address(T, v)) == v
    # адрес ребёнка = адрес родителя + индекс ребёнка
    assert address(T, CAT).tolist() == address(T, 8).tolist() + [0]
    assert address(T, LION).tolist() == address(T, 8).tolist() + [1]


def test_truncate_is_ancestor_and_berkovich_lift():
    for v in range(T.n_nodes):
        d = int(T.level[v])
        for k in range(d + 1):
            assert np.array_equal(truncate_address(T, v, k),
                                  address(T, ancestor_at_level(T, v, k)))
        assert np.array_equal(truncate_address(T, v, 99), address(T, v))
    # усечение ниже уровня LCA не различает: грубое понятие совпадает
    tri = int(T.level[lca_node(T, CAT, LION)])       # = 4
    assert np.array_equal(truncate_address(T, CAT, tri),
                          truncate_address(T, LION, tri))


# ---- согласованность с базовой ультраметрикой проекта ----

def test_interop_with_ultrametric_prime():
    tp = example_taxonomy(p=5)                        # простое; ветвление 2 < 5
    for a in range(tp.n_nodes):
        for b in range(tp.n_nodes):
            assert d_p(tp, a, b) == pytest.approx(d_p_via_ultrametric(tp, a, b))


# ---- языконезависимость ----

def test_find_word_multilingual():
    assert find_word(T, "кошка") == CAT
    assert find_word(T, "cat") == CAT
    assert find_word(T, "felis catus") == CAT
    assert find_word(T, "число") == NUMBER
    assert find_word(T, "нет-такого-слова") == -1


# ---- рост дерева ----

def test_add_child_growth():
    t = build_tree(["root", "a", "b"], (-1, 0, 0), p=5)
    t = add_child(t, 0, "c", words=["цэ", "c-word"])
    assert t.n_nodes == 4
    assert int(t.parent[3]) == 0
    assert depth(t, 3) == 1
    assert list(t.children[0]) == [1, 2, 3]
    assert find_word(t, "цэ") == 3 and find_word(t, "c-word") == 3
    assert lookup(t, address(t, 3)) == 3
    # сиблинги под корнем: LCA = корень (глубина 0) -> d_p = p^0 = 1
    assert d_p(t, 1, 3) == pytest.approx(1.0)
    assert d_p(t, 1, 2) == pytest.approx(1.0)
    assert d_p(t, 1, 1) == 0.0
    # углубляем: ребёнок узла 1
    t = add_child(t, 1, "a1")
    assert d_p(t, 1, 4) == pytest.approx(5 ** -1)      # LCA = узел 1 (глубина 1)
    assert d_p(t, 4, 3) == pytest.approx(1.0)          # LCA = корень (0)


# ---- ошибки ----

def test_build_errors():
    with pytest.raises(ValueError):        # два корня
        build_tree(["r", "a", "b"], (-1, -1, 0))
    with pytest.raises(ValueError):        # нет корня
        build_tree(["r", "a"], (0, 0))
    with pytest.raises(ValueError):        # parent[i] >= i
        build_tree(["r", "a"], (-1, 1))
    with pytest.raises(ValueError):        # ветвление > p
        build_tree(["r", "a", "b"], (-1, 0, 0), p=1)
    with pytest.raises(ValueError):        # пустое дерево
        build_tree([], ())
    with pytest.raises(ValueError):        # alias вне диапазона
        build_tree(["r"], (-1,), aliases={"x": 5})


def test_operation_errors():
    with pytest.raises(ValueError):
        depth(T, 99)
    with pytest.raises(ValueError):
        ancestor_at_level(T, CAT, 6)        # k > depth
    with pytest.raises(ValueError):
        truncate_address(T, CAT, -1)
    with pytest.raises(ValueError):
        d_p_via_ultrametric(T, 1, 2)        # ветвление = p (не дополнить цифрой p-1)
    assert lookup(T, np.array([9, 9])) == -1     # нет такого пути
    full = build_tree(["r", "a", "b"], (-1, 0, 0), p=2)
    with pytest.raises(ValueError):
        add_child(full, 0, "c")             # ветвление уже равно p=2
