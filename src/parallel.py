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

from src.berkovich_encoder import build_routes, tree_targets
from src.berkovich_model import SCHEMA_VERSION, BerkovichModel, code_version
from src.ontology_io import sha256_file

__all__ = [
    "MANIFEST_NAME",
    "train_part",
    "manifest_meta",
    "write_manifest",
    "read_manifest",
    "verify_manifest",
    "update_manifest_entry",
]

MANIFEST_NAME = "manifest.json"


def train_part(model: BerkovichModel, epochs: int = 20, route_weight: float = 0.5,
               seed: int = 0, sample: int = 20000) -> BerkovichModel:
    """Обучить часть **на её собственном дереве** (цели — граф-дистанции; опц. routing-CE).

    Ничего, кроме самой модели и ``numpy``, не требуется ⇒ вызов допустим на «чистой» машине
    (без онтологии, ``data/`` и остального проекта).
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
    routes = build_routes(t, max_candidates=32, seed=seed) if route_weight > 0 else None
    model.encoder.fit(pairs, targets, epochs=epochs, lr=0.05, batch=2048, seed=seed,
                      routes=routes, route_weight=route_weight)
    return model


def manifest_meta(model: BerkovichModel) -> Dict:
    """Общая (обязанная совпадать у всех частей) конфигурация."""
    return {"schema_version": int(SCHEMA_VERSION), "code_version": str(code_version()),
            "q": int(model.tree.q), "q_enc": int(model.encoder.q),
            "dim": int(model.encoder.dim), "beta": float(model.encoder.beta),
            "tau": float(model.encoder.tau)}


def write_manifest(directory: str, parts: List[BerkovichModel], kind: str = "split",
                   parent: str = None) -> Dict:
    """Записать ``manifest.json`` для **уже сохранённых** в ``directory`` частей ``part_0..part_k``.

    ``sha256`` берётся с диска ⇒ подмена файла части после записи манифеста будет обнаружена.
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

