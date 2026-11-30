# ==============================================================================
# ФАЙЛ: concept_tree.py
# НАЗНАЧЕНИЕ: Дерево понятий (Фаза 1): адрес/d_p/усечение/рост, мультиязычные алиасы.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4: p-адическое дерево понятий — «место слова на дереве».

Формализм (дизайн Stage 4, Фаза 1):
  * Узлы = понятия (смыслы), рёбра = isa (гиперонимия).
  * Адрес узла = путь от корня: ``digit_k`` = индекс ребёнка на глубине ``k``
    (``k = 0`` — выбор у корня). Индекс разряда = глубина, т.е. корневой выбор —
    МЛАДШИЙ разряд p-адического целого ``x = Σ_k digit_k · p**k``.
  * Метрика: ``d_p(u, v) = p ** (-depth(LCA(u, v)))``, ``0`` при ``u == v``.
  * Глубина ``L`` <-> точка Берковича радиуса ``p ** (-L)``: уровень абстракции =
    ``-log_p(radius)``. Усечение младших разрядов = подъём по Берковичу = грубое
    понятие (предок узла).

База ``p`` — ПРОСТОЕ число, не меньше ветвления (``max arity``), иначе цифра не
влезает в адрес; простота нужна для поля вычетов ``F_p`` и мультипликативности
``v_p`` (см. ``src/padic_base.py``). По умолчанию ``p = choose_base(max arity)``.

Алиасы (``aliases``) — поверхностные формы (любой язык) -> индекс узла. Это и есть
языконезависимость: «кошка» / «cat» / «felis catus» указывают на один узел дерева.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.padic_base import choose_base, require_prime
from src.ultrametric import ultra_dist


@dataclass(frozen=True)
class ConceptTree:
    """Корневое дерево понятий (immutable; рост — через ``add_child``)."""

    p: int                    # база p-адики: ПРОСТОЕ, >= max ветвления
    labels: tuple             # tuple[str], имя понятия по индексу узла
    parent: np.ndarray        # int, корень = -1
    level: np.ndarray         # int, глубина (корень = 0)
    children: tuple           # tuple[tuple[int, ...]], дети по индексу узла
    aliases: dict             # поверхностная форма (str) -> индекс узла

    @property
    def n_nodes(self) -> int:
        return int(self.parent.shape[0])

    @property
    def num_leaves(self) -> int:
        return int(sum(1 for c in self.children if len(c) == 0))

    @property
    def max_depth(self) -> int:
        return int(self.level.max()) if self.n_nodes else 0


def _children_of(parents: np.ndarray) -> tuple:
    children = [[] for _ in range(parents.shape[0])]
    for i in range(parents.shape[0]):
        if parents[i] >= 0:
            children[int(parents[i])].append(i)
    return tuple(tuple(c) for c in children)


def build_tree(labels, parents, p: int = None, aliases=None) -> ConceptTree:
    """Собирает и валидирует дерево.

    ``labels``  — последовательность str (имя понятия по индексу).
    ``parents`` — последовательность int; ровно один ``-1`` (корень), ``parent[i] < i``.
    ``p``       — база p-адики: ПРОСТОЕ число, ветвление каждого узла <= ``p``.
                  ``None`` -> ``choose_base(max arity)`` (наименьшее простое >= ветвления).
    ``aliases`` — dict[surface_form -> node_index] (любой язык).
    """
    labels = tuple(str(x) for x in labels)
    parents = np.asarray(parents, dtype=int)
    n = parents.shape[0]

    if n == 0:
        raise ValueError("дерево не должно быть пустым")
    if labels.__len__() != n:
        raise ValueError("len(labels) должен равняться len(parents)")
    roots = np.flatnonzero(parents == -1)
    if roots.size != 1:
        raise ValueError(f"ровно один корень (parent = -1), найдено {roots.size}")
    for i in range(n):
        if parents[i] >= i:
            raise ValueError("узлы должны идти в топологическом порядке (parent[i] < i)")
        if parents[i] < -1:
            raise ValueError("parent должен быть >= -1")

    children = _children_of(parents)
    if p is None:
        p = choose_base(max((len(c) for c in children), default=0))
    else:
        p = require_prime(p, name="p")
    for v in range(n):
        if len(children[v]) > p:
            raise ValueError(f"ветвление узла {v} = {len(children[v])} превышает базу p={p}")

    level = np.zeros(n, dtype=int)
    for i in range(n):
        if parents[i] >= 0:
            level[i] = level[parents[i]] + 1

    alias_map: dict = {}
    if aliases:
        for word, node in aliases.items():
            node = int(node)
            if not 0 <= node < n:
                raise ValueError(f"alias '{word}' -> узел {node} вне диапазона")
            alias_map[str(word)] = node

    return ConceptTree(p=int(p), labels=labels, parent=parents, level=level,
                       children=children, aliases=alias_map)


# ---- базовые операции ----

def depth(tree: ConceptTree, node: int) -> int:
    """Глубина узла (0 = корень)."""
    _check_node(tree, node)
    return int(tree.level[node])


def path_to_root(tree: ConceptTree, node: int) -> list[int]:
    """Путь от узла к корню (включительно), т.е. [node, ..., root]."""
    _check_node(tree, node)
    path = []
    v = node
    while v != -1:
        path.append(v)
        v = int(tree.parent[v])
    return path


def lca_node(tree: ConceptTree, a: int, b: int) -> int:
    """Индекс LCA узлов a и b (для a == b — сам узел)."""
    pa = path_to_root(tree, a)          # [a, ..., root]
    pb = path_to_root(tree, b)
    i, j = len(pa) - 1, len(pb) - 1     # старт с корней
    lca = pa[-1]
    while i >= 0 and j >= 0 and pa[i] == pb[j]:
        lca = pa[i]
        i -= 1
        j -= 1
    return int(lca)


def d_p(tree: ConceptTree, a: int, b: int) -> float:
    """p-адическая ультраметрика ``p ** (-depth(LCA))``; 0 при a == b."""
    if a == b:
        return 0.0
    return float(tree.p ** (-int(tree.level[lca_node(tree, a, b)])))


def address(tree: ConceptTree, node: int) -> np.ndarray:
    """Адрес узла: цифры ребёнка по глубине (индекс 0 = выбор у корня)."""
    _check_node(tree, node)
    path = path_to_root(tree, node)     # [node, ..., root]
    digits = []
    for k in range(len(path) - 1, 0, -1):     # от ребёнка корня к узлу
        v, par = path[k - 1], path[k]
        digits.append(tree.children[par].index(v))
    return np.array(digits, dtype=int)


def ancestor_at_level(tree: ConceptTree, node: int, k: int) -> int:
    """Предок узла на глубине ``k`` (``0 <= k <= depth(node)``)."""
    _check_node(tree, node)
    if not 0 <= k <= int(tree.level[node]):
        raise ValueError(f"k должен быть в [0, {tree.level[node]}]")
    v = node
    while int(tree.level[v]) > k:
        v = int(tree.parent[v])
    return int(v)


def truncate_address(tree: ConceptTree, node: int, T: int) -> np.ndarray:
    """Усечение младших разрядов: адрес предка на уровне ``min(T, depth)``.

    Это «подъём по Берковичу» = грубое понятие (уровень абстракции T).
    """
    if T < 0:
        raise ValueError("T должен быть неотрицательным")
    level = min(int(T), int(tree.level[node]))
    return address(tree, ancestor_at_level(tree, node, level))


def lookup(tree: ConceptTree, addr: np.ndarray) -> int:
    """Узел по адресу (обход от корня по цифрам); ``-1``, если пути нет."""
    v = 0
    for digit in np.asarray(addr, dtype=int):
        digit = int(digit)
        children = tree.children[v]
        if not 0 <= digit < len(children):
            return -1
        v = children[digit]
    return int(v)


def is_ancestor(tree: ConceptTree, u: int, v: int) -> bool:
    """``True``, если ``u`` — предок ``v`` (включая случай ``u == v``)."""
    _check_node(tree, u)
    _check_node(tree, v)
    if int(tree.level[u]) > int(tree.level[v]):
        return False
    return ancestor_at_level(tree, v, int(tree.level[u])) == u


def leaves(tree: ConceptTree) -> np.ndarray:
    """Индексы листьев (узлов без детей)."""
    return np.array([i for i, c in enumerate(tree.children) if len(c) == 0], dtype=int)


def find_word(tree: ConceptTree, surface: str) -> int:
    """Узел по поверхностной форме (label или alias, любой язык); ``-1`` если нет."""
    if surface in tree.aliases:
        return int(tree.aliases[surface])
    if surface in tree.labels:
        return int(tree.labels.index(surface))
    return -1


def add_child(tree: ConceptTree, parent: int, label: str, words=()) -> ConceptTree:
    """Рост дерева: добавляет ребёнка ``parent`` с именем ``label``.

    ``words`` — поверхностные формы (любой язык), привязываемые к НОВОМУ узлу.
    Возвращает новое ``ConceptTree`` (immutable; O(n)).
    """
    _check_node(tree, parent)
    if len(tree.children[parent]) >= tree.p:
        raise ValueError(
            f"ветвление узла {parent} = {len(tree.children[parent])} уже равно базе p={tree.p}"
        )
    new_index = tree.n_nodes
    labels = tree.labels + (str(label),)
    parents = np.concatenate([tree.parent, np.array([parent], dtype=int)])
    aliases = dict(tree.aliases)
    for word in words:
        aliases[str(word)] = new_index
    return build_tree(labels, parents, p=tree.p, aliases=aliases)


def d_p_via_ultrametric(tree: ConceptTree, a: int, b: int) -> float:
    """Тот же ``d_p``, но через ``src.ultrametric.ultra_dist`` (база ``tree.p`` — простое).

    Адреса дополняются цифрой ``tree.p - 1``; корректно при ветвлении < ``p``,
    т.е. реальные цифры <= ``p - 2`` и не совпадают с дополнением. Служит проверкой
    согласованности с базовой ультраметрикой проекта (``ultrametric``).
    """
    if max((len(c) for c in tree.children), default=0) >= tree.p:
        raise ValueError("d_p_via_ultrametric требует ветвление < p (цифра-заполнитель p-1)")
    if a == b:
        return 0.0
    va, vb = address(tree, a), address(tree, b)
    L = max(va.size, vb.size)
    pad = tree.p - 1
    pa = np.concatenate([va, np.full(L - va.size, pad, dtype=int)])
    pb = np.concatenate([vb, np.full(L - vb.size, pad, dtype=int)])
    return ultra_dist(pa, pb, p=tree.p)


def _check_node(tree: ConceptTree, node: int) -> None:
    if not isinstance(node, (int, np.integer)) or not 0 <= int(node) < tree.n_nodes:
        raise ValueError(f"узел {node!r} вне диапазона [0, {tree.n_nodes})")


# ---- демонстрационная таксономия (мультиязычные алиасы) ----

_EXAMPLE_LABELS = (
    "entity",            # 0
    "physical_object",   # 1
    "abstract_object",   # 2
    "animal",            # 3
    "mineral",           # 4
    "number",            # 5
    "mammal",            # 6
    "bird",              # 7
    "felid",             # 8
    "canid",             # 9
    "cat",               # 10
    "lion",              # 11
    "dog",               # 12
    "wolf",              # 13
    "sparrow",           # 14
    "eagle",             # 15
)
_EXAMPLE_PARENTS = (-1, 0, 0, 1, 1, 2, 3, 3, 6, 6, 8, 8, 9, 9, 7, 7)
_EXAMPLE_ALIASES = {
    "кошка": 10, "cat": 10, "felis catus": 10, "кот": 10,
    "лев": 11, "lion": 11,
    "собака": 12, "dog": 12,
    "волк": 13, "wolf": 13,
    "воробей": 14, "sparrow": 14,
    "орёл": 15, "eagle": 15,
    "животное": 3, "animal": 3,
    "число": 5, "number": 5,
    "минерал": 4, "mineral": 4,
}


def example_taxonomy(p: int = None) -> ConceptTree:
    """Демонстрационное дерево понятий (пример «кошка -> животное -> ...»).

    Ветвление <= 2, поэтому база по умолчанию ``choose_base(2) = 2`` (2-адическое);
    алиасы мультиязычные (языконезависимость: «кошка» / «cat» -> один узел).
    """
    return build_tree(_EXAMPLE_LABELS, _EXAMPLE_PARENTS, p=p, aliases=_EXAMPLE_ALIASES)


