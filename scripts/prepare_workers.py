# ==============================================================================
# ФАЙЛ: prepare_workers.py
# НАЗНАЧЕНИЕ: Подготовить ПОЛНУЮ модель к обучению в воркерах: иерархический split + манифест.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §3, docs/PARALLEL.md.
# ==============================================================================
"""Подготовка полной модели к распределённому обучению: ``hierarchical_split`` → ``part_*`` + манифест.

Полное дерево целиком не обучается, но ``train_part`` учит часть на **ограниченной** выборке пар
(``sample`` + рёбра), поэтому стоимость эпохи не растёт с размером части — полную модель можно
«нарезать» на много частей и учить их воркерами параллельно, затем ``merge``.

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\prepare_workers.py --lang en --k 120
    .\\.venv\\Scripts\\python.exe scripts\\prepare_workers.py --lang ru --k 50
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.berkovich_model import BerkovichModel                 # noqa: E402
from src.parallel import _max_parts, hierarchical_split, write_manifest  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=["en", "ru"])
    ap.add_argument("--k", type=int, default=120)
    ap.add_argument("--source", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = args.source or os.path.join(ROOT, "models", f"model_{args.lang}_full")
    out = args.out or os.path.join(ROOT, f"work_{args.lang}_full")
    model = BerkovichModel.load(src)
    maxp = int(_max_parts(model.tree, 0))
    if args.k > maxp:
        print(json.dumps({"error": f"k={args.k} > max_parts={maxp}"}, ensure_ascii=False))
        return 2
    t0 = time.time()
    parts, plan = hierarchical_split(model, int(args.k), seed=args.seed)
    t_split = time.time() - t0
    os.makedirs(out, exist_ok=True)
    sizes = []
    for g, p in enumerate(parts):
        p.save(os.path.join(out, f"part_{g}"))
        sizes.append(int(p.tree.n_nodes))
    man = write_manifest(out, parts, kind="hierarchical", parent=src, plan=plan)
    arr = np.asarray(sizes)
    res = {"lang": args.lang, "out": out, "k": len(parts), "max_parts": maxp,
           "n_nodes_source": int(model.tree.n_nodes),
           "part_nodes_min": int(arr.min()), "part_nodes_median": float(np.median(arr)),
           "part_nodes_max": int(arr.max()), "t_split_s": round(t_split, 1),
           "code_version": man["code_version"], "q": man["q"], "dim": man["dim"]}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
