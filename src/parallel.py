# ==============================================================================
# ФАЙЛ: parallel.py
# НАЗНАЧЕНИЕ: Параллельное обучение частей: манифест, транспорт, обучение части, версии.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Распределённый слой: части модели, манифест, обучение части, проверки при слиянии.

КОНТРАКТ (см. `docs/PARALLEL.md`):
  * **Часть** — обычный :class:`BerkovichModel` (своё дерево + энкодер) и **самодостаточна**:
    для её обучения нужны только ``numpy`` и её собственное дерево — **без онтологии и без `data/`**.
    Поэтому часть можно обучать на ПК без исходников и данных проекта (нужен лишь установленный пакет).
  * **Манифест** (``manifest.json``) фиксирует состав частей, их ``sha256`` и общую конфигурацию
    (``q/q_enc/dim/beta/tau``, ``schema_version``, ``code_version``); ``merge`` его проверяет, поэтому
    «перепутать/подменить/смешать версии» молча невозможно.
  * **Гарантия слияния** — ТОЧНАЯ **внутри** части (``max|Δd_B| ≈ 9e−16``); **между** частями
    ``d_B = ℓu + ℓv + 2`` (формула, а не обучение) ⇒ параллельная модель ≠ совместная по кросс-парам.
  * **Гранулярность одного уровня**: ``k ≤ ветвления корня``; глубже — вложенно через ``subtree``.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import numpy as np

from src.berkovich_encoder import BerkovichEncoder, build_routes, tree_targets
from src.berkovich_model import (SCHEMA_VERSION, BerkovichModel, _balanced_groups,
                                 code_version)
from src.fsutil import sha256_file
from src.padic_object import merge_trees

__all__ = [
    "MANIFEST_NAME",
    "train_part",
    "manifest_meta",
    "write_manifest",
    "read_manifest",
    "verify_manifest",
    "update_manifest_entry",
    "hierarchical_split",
    "merge_by_plan",
]

MANIFEST_NAME = "manifest.json"


def _val_loss(model, pairs, targets) -> float:
    """Ошибка ``mean((d_B − T)²)`` на отложенных парах (без градиентов)."""
    if pairs.shape[0] == 0:
        return float("nan")
    d = np.empty(pairs.shape[0], dtype=float)
    for k, (u, v) in enumerate(pairs):
        d[k] = model.hard_distance(int(u), int(v))
    return float(np.mean((d - np.asarray(targets, dtype=float)) ** 2))


def train_part(model: BerkovichModel, epochs: int = 20, route_weight: float = 0.5,
               seed: int = 0, sample: int = 20000, val_frac: float = 0.15,
               patience: int = 0, checkpoint: bool = True) -> dict:
    """Обучить часть **на её собственном дереве** (цели — граф-дистанции; опц. routing-CE).

    Ничего, кроме самой модели и ``numpy``, не требуется ⇒ вызов допустим на «чистой» машине.

    Управление качеством:
      * ``val_frac`` (доля пар) отделяется в **валидационную** выборку; на ней считается
        ``val_loss`` (без градиентов) — честная проверка обобщения, а не «подгонка к train»;
      * при ``patience > 0`` включается **ранняя остановка**: обучение прекращается, если
        ``val_loss`` не улучшается ``patience`` эпох подряд;
      * ``checkpoint=True`` — в модели остаётся **лучший по val_loss** набор параметров
        (а не последний), т.е. защита от переобучения.

    Возвращает ``info`` (``train_loss``/``val_loss`` по эпохам, ``best_val``/``best_epoch``,
    ``epochs_done``, ``stopped_early``). При ``val_frac=0`` — прежнее поведение (обучение
    ровно ``epochs`` эпох на всех парах).
    """
    t = model.tree
    n = t.n_nodes
    rng = np.random.default_rng(seed)
    edges = t.edges()
    ra = rng.integers(0, n, size=int(sample))
    rb = rng.integers(0, n, size=int(sample))
    keep = ra != rb
    ra, rb = ra[keep], rb[keep]
    ea = np.asarray([e[0] for e in edges], dtype=int)
    eb = np.asarray([e[1] for e in edges], dtype=int)
    pairs = np.stack([np.concatenate([ra, ea]), np.concatenate([rb, eb])], axis=1)
    targets = tree_targets(t, pairs)

    # отложенная выборка (стратифицированная по порядку, детерминированная по seed)
    val_pairs = val_targets = None
    if val_frac and float(val_frac) > 0.0:
        perm = rng.permutation(pairs.shape[0])
        n_val = int(round(float(val_frac) * pairs.shape[0]))
        if 0 < n_val < pairs.shape[0]:
            val_pairs, val_targets = pairs[perm[:n_val]], targets[perm[:n_val]]
            tr = perm[n_val:]
            pairs, targets = pairs[tr], targets[tr]

    routes = build_routes(t, max_candidates=32, seed=seed) if route_weight > 0 else None
    info: Dict = {"epochs_requested": int(epochs), "epochs_done": 0,
                  "train_loss": [], "val_loss": [], "best_val": float("nan"),
                  "best_epoch": 0, "stopped_early": False,
                  "val_pairs": 0 if val_pairs is None else int(val_pairs.shape[0]),
                  "train_pairs": int(pairs.shape[0])}

    best_state = (model.encoder.theta.copy(), model.encoder.level.copy())
    best_val = float("inf")
    no_improve = 0
    for ep in range(int(epochs)):
        model.encoder.fit(pairs, targets, epochs=1, lr=0.05, batch=2048, seed=seed + ep,
                          routes=routes, route_weight=route_weight)
        hist = list(getattr(model.encoder, "loss_history_", []) or [])
        info["train_loss"].append(float(hist[-1]) if hist else float("nan"))
        info["epochs_done"] = ep + 1
        if val_pairs is not None:
            vl = _val_loss(model, val_pairs, val_targets)
            info["val_loss"].append(vl)
            if vl < best_val - 1e-12:
                best_val, info["best_epoch"], no_improve = vl, ep + 1, 0
                best_state = (model.encoder.theta.copy(), model.encoder.level.copy())
            else:
                no_improve += 1
            if checkpoint:
                model.encoder.theta, model.encoder.level = best_state
            if patience and no_improve >= int(patience):
                info["stopped_early"] = True
                break
    if val_pairs is not None and checkpoint:
        # вернуть именно лучшие параметры (на случай последнего шага)
        if best_val < float("inf"):
            model.encoder.theta = best_state[0].copy()
            model.encoder.level = best_state[1].copy()
    info["best_val"] = (best_val if best_val < float("inf") else float("nan"))
    info["loss"] = [info["train_loss"][0] if info["train_loss"] else float("nan"),
                    info["train_loss"][-1] if info["train_loss"] else float("nan")]
    model.train_info = info
    return info



def manifest_meta(model: BerkovichModel) -> Dict:
    """Общая (обязанная совпадать у всех частей) конфигурация."""
    return {"schema_version": int(SCHEMA_VERSION), "code_version": str(code_version()),
            "q": int(model.tree.q), "q_enc": int(model.encoder.q),
            "dim": int(model.encoder.dim), "beta": float(model.encoder.beta),
            "tau": float(model.encoder.tau)}


def write_manifest(directory: str, parts: List[BerkovichModel], kind: str = "split",
                   parent: str = None, plan: Dict = None) -> Dict:
    """Записать ``manifest.json`` для **уже сохранённых** в ``directory`` частей ``part_0..part_k``.

    ``sha256`` берётся с диска ⇒ подмена файла части после записи манифеста будет обнаружена.
    ``plan`` (для иерархического разбиения) сохраняется в манифесте и исполняется ``merge_by_plan``.
    """
    parts = list(parts)
    if not parts:
        raise ValueError("нет частей для манифеста")
    base = manifest_meta(parts[0])
    for p in parts[1:]:
        if manifest_meta(p) != base:
            raise ValueError("части различаются конфигурацией (q/dim/beta/tau/версии)")
    entries = []
    for g, p in enumerate(parts):
        rel = f"part_{g}"
        npz = os.path.join(directory, rel, "model.npz")
        if not os.path.isfile(npz):
            raise FileNotFoundError(f"часть не сохранена: {npz} (сначала model.save)")
        entries.append({"path": rel, "n_nodes": int(p.tree.n_nodes), "sha256": sha256_file(npz)})
    man = dict(base)
    man.update(kind=str(kind), parent=parent, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
               parts=entries)
    if plan is not None:
        man["plan"] = plan
    with open(os.path.join(directory, MANIFEST_NAME), "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=1)
    return man


def read_manifest(directory: str) -> Dict:
    """Прочитать ``manifest.json`` из каталога частей."""
    path = os.path.join(directory, MANIFEST_NAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"нет манифеста: {path}")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def verify_manifest(directory: str, require_same_code: bool = True) -> Dict:
    """Проверить манифест перед слиянием: версии, состав, ``sha256`` каждой части.

    Возвращает манифест; бросает ``ValueError`` при несовпадении (молчаливое смешивание частей
    другой версии/конфигурации исключено).
    """
    man = read_manifest(directory)
    if int(man.get("schema_version", -1)) != int(SCHEMA_VERSION):
        raise ValueError(f"schema_version манифеста={man.get('schema_version')} != текущей="
                         f"{SCHEMA_VERSION} — пересоберите части этим же пакетом")
    if require_same_code and str(man.get("code_version", "")) != str(code_version()):
        raise ValueError("части обучены другой версией кода (code_version не совпал) — "
                         "переобучите части или используйте ту же версию пакета")
    for e in man.get("parts", ()):
        npz = os.path.join(directory, e["path"], "model.npz")
        if not os.path.isfile(npz):
            raise FileNotFoundError(f"часть отсутствует: {npz}")
        actual = sha256_file(npz)
        if actual != e["sha256"]:
            raise ValueError(f"sha256 части {e['path']} не совпал: {actual[:12]}… != "
                             f"{str(e['sha256'])[:12]}… (файл подменён/изменён)")
    return man


def update_manifest_entry(directory: str, part_rel: str, trained: bool = True) -> Dict:
    """Обновить ``sha256`` части после обучения (вызывает воркер)."""
    man = read_manifest(directory)
    for e in man.get("parts", ()):
        if e["path"] == part_rel:
            e["sha256"] = sha256_file(os.path.join(directory, part_rel, "model.npz"))
            e["trained"] = bool(trained)
    with open(os.path.join(directory, MANIFEST_NAME), "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=1)
    return man


# ==============================================================================
# Иерархическое разбиение/слияние — снимает ограничение k <= ветвления корня
# ==============================================================================
#
# Обычный `split` режет по ДЕТЯМ КОРНЯ (k <= arity(root)), а `merge` подвешивает части под ОДИН
# новый корень. Чтобы резать мельче, дерево «раскрывается» вглубь:
#   * узел, который раскрыли, становится ВНУТРЕННИМ («позвоночник») и при слиянии создаётся заново
#     как свежий узел (без обученного состояния — ровно как корень при обычном слиянии);
#   * части — поддеревья нижележащего уровня; если детей у раскрытого узла больше, чем нужно
#     частей, часть = ГРУППА поддеревьев-сиблингов (синтетический корень группы, как в плоском split).
# План — дерево: лист `{"part": name}` = часть, внутренний `{"id": <id>, "children": [...]}` =
# свежий узел с этим id. План пишется в манифест и исполняется `merge_by_plan`.


def _subtree_size(tree, v: int) -> int:
    """Число узлов в поддереве ``v`` (включая ``v``)."""
    n, stack = 0, [int(v)]
    while stack:
        u = stack.pop()
        n += 1
        stack.extend(tree.children[u])
    return n


def _max_parts(tree, v: int) -> int:
    """Максимум частей, на которые можно разбить поддерево ``v`` (при ``k <= max_parts``).

    Лист — 1. Иначе узел раскрывается (сам становится свежим, частью быть не может), и максимум
    равен сумме максимумов детей. Для «цепочки» (один ребёнок) это тоже 1, а не число узлов.
    """
    kids = tree.children[v]
    if not kids:
        return 1
    return int(sum(_max_parts(tree, c) for c in kids))


def _distribute(caps: List[int], budget: int) -> List[int]:
    """Распределить ``budget`` частей по детям с ёмкостями ``caps`` (= ``_max_parts``, >= 1).

    Жадный баланс по остаточной ёмкости (``cap_i - k_i``): крупные поддеревья получают больше
    частей. Сумма всегда равна ``budget``; ``1 <= k_i <= cap_i`` гарантирует выполнимость.
    """
    m = len(caps)
    if m == 0:
        raise ValueError("нет детей для распределения частей")
    if budget < m:
        raise ValueError(f"k={budget} меньше числа детей корня ({m})")
    if budget > int(sum(caps)):
        raise ValueError(f"k={budget} больше максимума частей ({int(sum(caps))}) для этого дерева: "
                         f"предок-узел становится свежим (частью быть не может), поэтому «лишние» "
                         f"части недостижимы")
    k = [1] * m
    extra = int(budget) - m
    while extra > 0:
        cands = [i for i in range(m) if k[i] < caps[i]]
        if not cands:
            raise ValueError("не удалось распределить k по поддеревьям")
        i = max(cands, key=lambda j: (caps[j] - k[j], -caps[j], -j))
        k[i] += 1
        extra -= 1
    return k


def _decompose(tree, node: int, budget: int):
    """Рекурсивно разбить поддерево ``node`` на ровно ``budget`` частей.

    Возвращает ``(parts, plan_node)``: ``parts`` — список ``PadicTree`` (листья плана в том же
    порядке DFS, что и листья ``plan_node``); ``plan_node`` — узел плана (``{"leaf": True}`` либо
    ``{"id": ..., "children": [...]}``).
    """
    kids = list(tree.children[node])
    if budget <= 1 or not kids:
        return [tree.subtree(node)], {"leaf": True}
    if budget <= len(kids):
        # глубже резать не нужно: группируем детей в `budget` частей (плоский разрез этого узла)
        groups = _balanced_groups([_subtree_size(tree, c) for c in kids], int(budget))
        parts, children = [], []
        for gi, idxs in enumerate(groups):
            subs = [tree.subtree(kids[i]) for i in idxs]
            part = (merge_trees(subs, root_id=f"__grp{gi}_{tree.ids[node]}__", q=tree.q)
                    if len(subs) > 1 else subs[0])
            parts.append(part)
            children.append({"leaf": True})
        return parts, {"id": tree.ids[node], "children": children}
    # частей больше, чем детей: распределяем бюджет по детям и раскрываем их рекурсивно
    caps = [_max_parts(tree, c) for c in kids]
    budgets = _distribute(caps, int(budget))
    parts, children = [], []
    for c, b in zip(kids, budgets):
        sub_parts, sub_plan = _decompose(tree, c, b)
        parts.extend(sub_parts)
        children.append(sub_plan)
    return parts, {"id": tree.ids[node], "children": children}


def _name_plan(plan_node: Dict, counter: List[int]) -> Dict:
    """Заменить листья плана на ``{"part": "part_i"}`` (порядок DFS = порядок ``parts``)."""
    if plan_node.get("leaf"):
        name = f"part_{counter[0]}"
        counter[0] += 1
        return {"part": name}
    return {"id": plan_node["id"],
            "children": [_name_plan(c, counter) for c in plan_node["children"]]}


def _enrich_plan(plan_node: Dict, tree, glosses: Dict) -> Dict:
    """Донести леммы/глоссу до внутренних (свежих) узлов плана.

    Свежие узлы создаются при слиянии без обучения, поэтому их подписи нужно сохранить в плане,
    иначе ``classify``/``find_nodes`` не найдут слово по лемме (узел «терял» имя).
    """
    if "part" in plan_node:
        return plan_node
    nid = str(plan_node["id"])
    plan_node["labels"] = [str(x) for x in tree.labels.get(nid, ())]
    plan_node["gloss"] = str((glosses or {}).get(nid, "") or "")
    for c in plan_node["children"]:
        _enrich_plan(c, tree, glosses)
    return plan_node


def hierarchical_split(model: BerkovichModel, k: int, seed: int = 0):
    """Разбить модель на **ровно ``k``** частей, допуская ``k`` вплоть до числа узлов.

    При ``k <= ветвления корня`` план плоский (совместим с ``split_into_models``). Если ``k``
    больше, дерево раскрывается вглубь: промежуточные предки становятся свежими (внутренними)
    узлами, а части — поддеревьями нижележащего уровня. Возвращает ``(parts, plan)``; ``plan``
    кладётся в манифест и исполняется ``merge_by_plan`` (гарантия точности — **внутри** части).
    """
    if int(k) < 1:
        raise ValueError("k должен быть >= 1")
    tree = model.tree
    if not tree.children[0]:
        raise ValueError("у корня нет детей — нечего разбивать")
    part_trees, plan_node = _decompose(tree, 0, int(k))
    plan_root = _name_plan(plan_node, [0])
    _enrich_plan(plan_root, tree, model.glosses)
    dim = max(2, tree.max_depth)
    q = int(tree.q)
    parts = [BerkovichModel(pt, BerkovichEncoder(pt.n_nodes, dim=dim, q=q, seed=seed + g),
                            lang=model.lang, root=model.root)
             for g, pt in enumerate(part_trees)]
    plan = {"kind": "hierarchical", "k": len(parts), "root": plan_root}
    return parts, plan


def _padded_encoder(enc, dim: int):
    """Энкодер с ``theta``, дополненной нулями до ``dim`` (слияние частей разной глубины).

    Лишние нулевые столбцы не влияют на ``d_B`` (адрес усечён до ``round(level)`` <= глубины узла),
    поэтому дополнение безопасно и позволяет сливать результаты подпланов разной размерности.
    """
    if int(enc.dim) == int(dim):
        return enc
    if int(enc.dim) > int(dim):
        raise ValueError("нельзя уменьшить dim при слиянии")
    e = BerkovichEncoder(int(enc.n_nodes), dim=int(dim), q=int(enc.q),
                         beta=float(enc.beta), tau=float(enc.tau), seed=0)
    th = np.zeros((int(enc.n_nodes), int(dim)))
    th[:, :int(enc.dim)] = np.asarray(enc.theta, dtype=float)
    e.theta = th
    e.level = np.asarray(enc.level, dtype=float).copy()
    return e


def merge_by_plan(plan: Dict, parts: Dict[str, BerkovichModel]) -> BerkovichModel:
    """Слить части по плану ``hierarchical_split`` — обратная к нему операция.

    Узел плана ``{"part": name}`` — готовая часть; ``{"id": ..., "children": [...]}`` — свежий узел
    с этим id, под который подвешиваются результаты детей. Точность — ВНУТРИ каждой части
    (``max|Δd_B| ≈ 1e-16``); между частями ``d_B`` задаётся формулой (первый разряд группы).
    """
    if not plan or plan.get("kind") != "hierarchical":
        raise ValueError("нужен план kind='hierarchical' (см. hierarchical_split)")

    backbone: Dict[str, tuple] = {}            # id -> (labels, gloss) свежих (внутренних) узлов

    def build(node: Dict) -> BerkovichModel:
        if "part" in node:
            name = node["part"]
            if name not in parts:
                raise KeyError(f"в плане есть часть {name!r}, которой нет среди загруженных")
            return parts[name]
        inputs = [build(c) for c in node["children"]]
        dim = max(int(m.encoder.dim) for m in inputs)
        for m in inputs:
            m.encoder = _padded_encoder(m.encoder, dim)
        merged = BerkovichModel.merge(inputs, root_id=str(node["id"]))
        labels = tuple(str(x) for x in (node.get("labels") or ()))
        if labels:
            merged.tree.labels[str(node["id"])] = labels       # чтобы classify нашёл по лемме
        backbone[str(node["id"])] = (labels, str(node.get("gloss", "") or ""))
        return merged

    out = build(plan["root"])
    for nid, (labels, gloss) in backbone.items():             # проставить подписи в ФИНАЛ
        if labels:
            out.tree.labels[nid] = labels
        if gloss:
            out.glosses[nid] = gloss
    return out

