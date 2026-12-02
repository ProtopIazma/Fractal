# ==============================================================================
# ФАЙЛ: padic_object.py
# НАЗНАЧЕНИЕ: PadicTree: адрес/d_p/route/ancestor/merge/split/add_child (структура дерева).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — ядро объекта: p-адическое дерево понятий (геометрия/адрес/d_p/рост/слияние).

Узлы = концепты (синсеты) + синтетический корень. Адрес узла = последовательность
индексов детей от корня (младший разряд = выбор у корня). Ультраметрика чтения:
    d_p(u, v) = q ** (-depth(LCA(u, v))),  0 при u == v,
где LCA-depth = длина общего префикса адресов; база q = наименьшее ПРОСТОЕ
>= max_arity (``choose_base``; Q1a). Простота нужна для мультипликативности оценки
``v_q`` и поля вычетов ``F_q`` — см. ``src/padic_base.py``.

Инварианты (контракт): I1 ламинарность, I2 ветвление <= q, I4 адрес<->узел,
I5 один корень (синтетический), I10 рекурсивность (структурная), I11 фрактальность
(инвариантность к q^Z), I12 декомпозируемость, I13 слияние (``merge_trees``).

Модуль НЕ обучает позиции (это отдельный слой A1/L1) — он даёт геометрию/структуру
поверх онтологии и операции роста/слияния над ней.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Tuple

from src.tree_ops import single_parent
from src.padic_base import choose_base, require_prime

if TYPE_CHECKING:                                  # тип только для аннотаций, без импорта в рантайме
    from src.ontology_io import Ontology

__all__ = ["PadicTree", "build_padic_tree", "merge_trees", "split_tree"]

ROOT_ID = "__root__"


@dataclass
class PadicTree:
    q: int                                     # база p-адики: ПРОСТОЕ, >= ветвления
    ids: Tuple[str, ...]                       # ids[i] — идентификатор узла
    parent: Tuple[int, ...]                    # parent[i] = -1 у корня
    labels: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.ids)
        if len(self.parent) != n:
            raise ValueError("len(parent) != len(ids)")
        children: List[List[int]] = [[] for _ in range(n)]
        roots = 0
        for i, p in enumerate(self.parent):
            if p == -1:
                roots += 1
            else:
                if not 0 <= p < i:
                    raise ValueError("parent[i] должен ссылаться на узел с меньшим индексом")
                children[p].append(i)
        if n and roots != 1:
            raise ValueError(f"ровно один корень, найдено {roots}")
        self._children: Tuple[Tuple[int, ...], ...] = tuple(tuple(c) for c in children)
        require_prime(self.q, name="q")            # база p-адики обязана быть простой
        if self.max_arity > self.q:
            raise ValueError(f"max_arity={self.max_arity} > q={self.q}")
        level = [0] * n
        for i, p in enumerate(self.parent):
            if p != -1:
                level[i] = level[p] + 1
        self._level: Tuple[int, ...] = tuple(level)

    # ---- базовое ----

    @property
    def n_nodes(self) -> int:
        return len(self.ids)

    @property
    def children(self) -> Tuple[Tuple[int, ...], ...]:
        return self._children

    @property
    def level(self) -> Tuple[int, ...]:
        return self._level

    @property
    def max_depth(self) -> int:
        return int(max(self._level)) if self._level else 0

    @property
    def max_arity(self) -> int:
        return max((len(c) for c in self._children), default=0)

    def index(self) -> Dict[str, int]:
        return {nid: i for i, nid in enumerate(self.ids)}

    def depth(self, i: int) -> int:
        return int(self._level[int(i)])

    def route(self, i: int) -> List[int]:
        """Путь от корня к узлу: [root, ..., i]."""
        i = int(i)
        path: List[int] = []
        while i != -1:
            path.append(i)
            i = int(self.parent[i])
        return path[::-1]

    def address(self, i: int) -> Tuple[int, ...]:
        """Адрес узла: индексы детей от корня (мл. разряд = выбор у корня)."""
        path = self.route(i)
        digits: List[int] = []
        for k in range(1, len(path)):
            v, par = path[k], path[k - 1]
            digits.append(self._children[par].index(v))
        return tuple(digits)

    def lca_depth(self, i: int, j: int) -> int:
        ai, aj = self.address(i), self.address(j)
        k = 0
        while k < len(ai) and k < len(aj) and ai[k] == aj[k]:
            k += 1
        return k

    def d_p(self, i: int, j: int) -> float:
        i, j = int(i), int(j)
        if i == j:
            return 0.0
        return float(self.q ** (-self.lca_depth(i, j)))

    def is_ancestor(self, u: int, v: int) -> bool:
        au = self.address(u)
        return self.address(v)[: len(au)] == au

    def ancestor_at_level(self, v: int, k: int) -> int:
        path = self.route(v)
        if not 0 <= k < len(path):
            raise ValueError(f"k должен быть в [0, {len(path) - 1}]")
        return path[k]

    def edges(self) -> List[Tuple[int, int]]:
        return [(i, int(p)) for i, p in enumerate(self.parent) if p != -1]

    def to_dist_fn(self):
        """``dist_fn(i, j)`` для харнесса (``stage4_eval``)."""
        return lambda i, j: self.d_p(i, j)

    def subtree(self, v: int) -> "PadicTree":
        """Поддерево с корнем ``v`` (перенумеровано; ``v`` -> индекс 0). Сохраняет ``q``.

        Нужно для **вложенного** параллельного обучения: ``split_into_models`` даёт не более
        ``arity(root)`` частей, а глубже резать можно явно — ``tree.subtree(v)``.
        """
        v = int(v)
        if not 0 <= v < self.n_nodes:
            raise ValueError("v вне диапазона")
        order: List[int] = []
        stack = [v]
        while stack:
            u = stack.pop()
            order.append(u)
            stack.extend(reversed(self._children[u]))
        pos = {u: k for k, u in enumerate(order)}
        parent = tuple(-1 if u == v else pos[int(self.parent[u])] for u in order)
        ids = tuple(self.ids[u] for u in order)
        labels = {nid: self.labels.get(nid, ()) for nid in ids}
        return PadicTree(q=self.q, ids=ids, parent=parent, labels=labels)

    def mdl_cost(self, lam_nodes: float = 1.0, lam_edges: float = 1.0) -> float:
        e = sum(1 for p in self.parent if p != -1)
        return float(lam_nodes * self.n_nodes + lam_edges * e)

    def add_child(self, parent_idx: int, child_id: str, child_label=()) -> "PadicTree":
        """Рост: новый ребёнок (структурная рекурсия; инварианты сохраняются)."""
        p = int(parent_idx)
        if not 0 <= p < self.n_nodes:
            raise ValueError("parent_idx вне диапазона")
        if len(self._children[p]) >= self.q:
            raise ValueError(f"ветвление {p} уже равно q={self.q}")
        ids = self.ids + (str(child_id),)
        parent = self.parent + (p,)
        labels = dict(self.labels)
        labels[str(child_id)] = tuple(child_label)
        return PadicTree(q=self.q, ids=ids, parent=parent, labels=labels)


def _depths(sp: Dict[str, str]) -> Dict[str, int]:
    """Глубины узлов леса ``sp`` (родитель = ``sp[node]`` или None у корня)."""
    depth: Dict[str, int] = {}

    def resolve(nid: str) -> int:
        if nid in depth:
            return depth[nid]
        p = sp.get(nid)
        depth[nid] = 0 if p is None else resolve(p) + 1
        return depth[nid]

    for nid in sp:
        resolve(nid)
    return depth


def build_padic_tree(ontology: Ontology, root_id: str = ROOT_ID, q: int = None,
                     synthetic_root: bool = True) -> PadicTree:
    """Построить ``PadicTree`` из онтологии (DAG -> лес ``single_parent``).

    ``synthetic_root=True`` (по умолчанию): добавить общий синтетический корень
    (все корни онтологии становятся его детьми).
    ``synthetic_root=False``: онтология должна иметь ровно один корень — он и станет
    узлом 0 (нужно для точной параллельной декомпозиции/слияния без лишних уровней).
    ``q`` по умолчанию = наименьшее простое ``>= max_arity`` (``choose_base``, Q1a).
    """
    sp = single_parent(ontology.parents)
    depth = _depths(sp)
    if synthetic_root:
        node_ids = [root_id] + sorted(ontology.node_ids, key=lambda n: (depth.get(n, 0), n))
        index = {nid: i for i, nid in enumerate(node_ids)}
        parent = [-1] * len(node_ids)
        for nid in ontology.node_ids:
            p = sp.get(nid)
            parent[index[nid]] = index[p] if (p is not None and p in index) else index[root_id]
    else:
        roots = [n for n in ontology.node_ids if sp.get(n) is None]
        if len(roots) != 1:
            raise ValueError(f"synthetic_root=False требует ровно один корень, найдено {len(roots)}")
        node_ids = sorted(ontology.node_ids, key=lambda n: (depth.get(n, 0), n))
        index = {nid: i for i, nid in enumerate(node_ids)}
        parent = [-1] * len(node_ids)
        for nid in ontology.node_ids:
            p = sp.get(nid)
            parent[index[nid]] = index[p] if p is not None else -1
    if q is None:
        counts: Dict[int, int] = {}
        for i, p in enumerate(parent):
            if p != -1:
                counts[p] = counts.get(p, 0) + 1
        q = choose_base(max(counts.values(), default=1))
    labels = {nid: tuple(ontology.labels.get(nid, ())) for nid in node_ids}
    return PadicTree(q=int(q), ids=tuple(node_ids), parent=tuple(parent), labels=labels)


def merge_trees(trees, root_id: str = ROOT_ID, q: int = None) -> PadicTree:
    """M1: слить деревья под общий (новый) корень.

    Точное объединение (ламинарность, I12): корни деревьев становятся детьми нового корня,
    индексы перенумеровываются. Канонический (gauge) порядок = порядок аргументов;
    вызывающий сортирует их детерминированно.
    """
    trees = list(trees)
    ids: List[str] = [root_id]
    parent: List[int] = [-1]
    labels: Dict[str, Tuple[str, ...]] = {root_id: ()}
    for t in trees:
        if t.ids and t.parent[0] != -1:
            raise ValueError("у сливаемого дерева узел 0 должен быть корнем")
        off = len(ids)
        ids.extend(t.ids)
        parent.extend(-1 if p == -1 else p + off for p in t.parent)
        labels.update(t.labels)
        if t.n_nodes:
            parent[off] = 0                     # подвесить корень дерева под новый корень
    if q is None:
        counts: Dict[int, int] = {}
        for i, p in enumerate(parent):
            if p != -1:
                counts[p] = counts.get(p, 0) + 1
        q = choose_base(max(counts.values(), default=1))
    return PadicTree(q=int(q), ids=tuple(ids), parent=tuple(parent), labels=labels)

def split_tree(tree: PadicTree, branch: int) -> PadicTree:
    """Обратная к ``merge_trees``: выделить ``branch``-е поддерево корня в отдельное дерево.

    ``split_tree(merge_trees([A, B]), g)`` возвращает A (g=0) или B (g=1) с точностью до
    перенумерации — точный round-trip (``merge`` ↔ ``split``), что даёт рекурсивность и
    возможность продолжать работу параллельно после слияния.
    """
    root_children = tree.children[0]
    if not 0 <= int(branch) < len(root_children):
        raise ValueError(f"branch={branch} вне диапазона [0, {len(root_children)})")
    sub_root = root_children[int(branch)]
    order = [sub_root]
    i = 0
    while i < len(order):
        v = order[i]
        i += 1
        order.extend(tree.children[v])
    index = {v: k for k, v in enumerate(order)}
    parent = tuple(-1 if v == sub_root else index[int(tree.parent[v])] for v in order)
    ids = tuple(tree.ids[v] for v in order)
    labels = {nid: tree.labels.get(nid, ()) for nid in ids}
    return PadicTree(q=tree.q, ids=ids, parent=parent, labels=labels)


