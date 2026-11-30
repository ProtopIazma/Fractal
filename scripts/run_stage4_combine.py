# ==============================================================================
# ФАЙЛ: run_stage4_combine.py
# НАЗНАЧЕНИЕ: Общее ядро W: остаток/точность цифр родителя, экономия параметров.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — отчёт по общему фрактальному оператору combine (вариант 1).

Вопрос: объясняет ли **одно** обучаемое ядро ``W`` (общее на всех уровнях) всю иерархию?
Меряем остаток реконструкции родителя из агрегата детей (fractality) на отложенных
внутренних узлах, точность совпадения цифр и экономию параметров (``D^2+D`` vs ``n_internal·D``).

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_stage4_combine.py --limit 1500
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.ontology_io import Ontology, load_wordnet, single_parent      # noqa: E402
from src.padic_combine import SharedCombine, children_aggregate_pairs  # noqa: E402
from src.padic_object import build_padic_tree                          # noqa: E402


def bfs_subgraph(child_of_parent, root, limit):
    order, seen = [root], {root}
    i = 0
    while i < len(order) and len(order) < limit:
        p = order[i]; i += 1
        for c in child_of_parent.get(p, ()):
            if c not in seen:
                seen.add(c); order.append(c)
                if len(order) >= limit:
                    break
    return order


def synthetic_capability(dim=4, seed=0):
    """Демонстрация способности: если иерархия сгенерирована ОДНИМ W, оно восстанавливается."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(200, dim))
    Wt = rng.normal(size=(dim, dim)); b = rng.normal(size=dim)
    Y = X @ Wt.T + b
    sc = SharedCombine(dim=dim).fit(X[:150], Y[:150])
    return sc.residual(X[150:], Y[150:])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "wordnet"))
    ap.add_argument("--root", default="animal")
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    onto = load_wordnet(args.data_dir)
    sp = single_parent(onto.parents)
    child_of_parent: dict = {}
    for c, p in sp.items():
        if p is not None:
            child_of_parent.setdefault(p, []).append(c)
    roots = [n for n in onto.node_ids if sp.get(n) is None]
    if args.root in sp:
        root = args.root
    else:
        key = args.root.lower()
        cands = sorted(n for n in onto.node_ids
                       if any(key in w for w in onto.labels.get(n, ())))
        root = cands[0] if cands else (roots[0] if roots else onto.node_ids[0])
    nodes = bfs_subgraph(child_of_parent, root, args.limit)
    index = {nid: i for i, nid in enumerate(nodes)}
    sub = Ontology(name="sub", node_ids=tuple(nodes),
                   labels={nid: onto.labels.get(nid, ()) for nid in nodes},
                   parents={nid: tuple(p for p in [sp.get(nid)] if p in index) for nid in nodes})
    t = build_padic_tree(sub)
    internal = [v for v in range(t.n_nodes) if t.children[v]]
    X, Y = children_aggregate_pairs(t)
    assert X.shape[0] == len(internal)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(internal))
    n_te = max(1, int(args.test_frac * len(internal)))
    te, tr = perm[:n_te], perm[n_te:]

    sc = SharedCombine(dim=t.max_depth, q=t.q).fit(X[tr], Y[tr])
    lines = [f"subgraph root={root} nodes={t.n_nodes} internal={len(internal)} "
             f"D={t.max_depth} q={t.q}",
             f"[capability] synthetic residual (one W, held-out) = {synthetic_capability():.2e}",
             f"[params] shared={sc.n_params}  per-node={len(internal) * t.max_depth}  "
             f"(economy x{len(internal) * t.max_depth / sc.n_params:.1f})",
             f"[fractality] residual fit={sc.residual(X[tr], Y[tr]):.4f}  "
             f"held-out={sc.residual(X[te], Y[te]):.4f}  "
             f"digit-acc(held-out)={sc.digit_accuracy(X[te], Y[te]):.3f}"]

    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "combine_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
