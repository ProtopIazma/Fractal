# ==============================================================================
# ФАЙЛ: prepare_workers_pos.py
# НАЗНАЧЕНИЕ: Нарезка ПОЛНОЙ модели ПО ЧАСТЯМ РЕЧИ (entity/action/property/manner) для воркеров.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §3, docs/PARALLEL.md.
# ==============================================================================
"""Нарезка полной модели ПО ЧАСТЯМ РЕЧИ: отдельные подмодели на тип (entity/action/property/manner).

Типовые корни — дети корня (``__type_<t>__``). Каждое типовое поддерево режется независимо
(``hierarchical_split``) в ``work_<lang>_<type>/`` (+ манифест). Такой разрез делает части ровнее,
чем нарезка всего multipos-дерева (меньше «цепочек» из-за меньшего размера поддерева).

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\prepare_workers_pos.py --lang en --k 40
    .\\.venv\\Scripts\\python.exe scripts\\prepare_workers_pos.py --lang ru --k 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.berkovich_encoder import BerkovichEncoder                       # noqa: E402
from src.berkovich_model import BerkovichModel                          # noqa: E402
from src.parallel import _max_parts, hierarchical_split, write_manifest  # noqa: E402


def _pos_roots(tree):
    """Дети корня, являющиеся типовыми узлами ``__type_<t>__`` -> [(type, index)]."""
    out = []
    for c in tree.children[0]:
        tid = str(tree.ids[c])
        if tid.startswith("__type_") and tid.endswith("__"):
            out.append((tid[len("__type_"):-2], int(c)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=["en", "ru"])
    ap.add_argument("--k", type=int, default=40, help="ВСЕГО частей (распределяются по частям речи)")
    ap.add_argument("--source", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = args.source or os.path.join(ROOT, "models", f"model_{args.lang}_full")
    model = BerkovichModel.load(src)
    tree = model.tree
    roots = _pos_roots(tree)
    if not roots:
        print(json.dumps({"error": "в дереве нет типовых корней __type_*__"}, ensure_ascii=False))
        return 2

    sizes = {t: int(tree.subtree(c).n_nodes) for t, c in roots}
    total = sum(sizes.values())
    # распределить общий k по частям речи пропорционально размеру (>=1, <= max_parts)
    caps = {t: int(_max_parts(tree.subtree(c), 0)) for t, c in roots}
    ks = {t: max(1, min(caps[t], int(round(args.k * sizes[t] / total)))) for t, _ in roots}
    # подправить сумму под args.k (в пределах caps)
    while sum(ks.values()) < args.k:
        cand = max((t for t in ks if ks[t] < caps[t]), key=lambda t: sizes[t], default=None)
        if cand is None:
            break
        ks[cand] += 1
    while sum(ks.values()) > args.k:
        cand = max((t for t in ks if ks[t] > 1), key=lambda t: sizes[t], default=None)
        if cand is None:
            break
        ks[cand] -= 1

    result = {"lang": args.lang, "source": src, "n_nodes": int(tree.n_nodes), "pos": {}}
    for t, c in roots:
        sub = tree.subtree(c)
        submodel = BerkovichModel(sub, BerkovichEncoder(sub.n_nodes, dim=max(2, sub.max_depth),
                                                        q=sub.q, seed=args.seed),
                                  lang=model.lang, root=str(tree.ids[c]))
        parts, plan = hierarchical_split(submodel, ks[t], seed=args.seed)
        out = os.path.join(ROOT, f"work_{args.lang}_{t}")
        os.makedirs(out, exist_ok=True)
        arr = []
        for g, p in enumerate(parts):
            p.save(os.path.join(out, f"part_{g}"))
            arr.append(int(p.tree.n_nodes))
        man = write_manifest(out, parts, kind="hierarchical", parent=src, plan=plan)
        a = np.asarray(arr) if arr else np.asarray([0])
        result["pos"][t] = {"out": out, "n_nodes": sizes[t], "max_parts": caps[t], "k": len(parts),
                            "part_min": int(a.min()), "part_median": float(np.median(a)),
                            "part_max": int(a.max()), "code_version": man["code_version"]}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
