# ==============================================================================
# ФАЙЛ: run_stage4_berkovich_full.py
# НАЗНАЧЕНИЕ: Полный WordNet (minibatch, цели из дерева без матрицы).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — масштаб до ПОЛНОГО WordNet (82115 узлов) через minibatch-обучение.

Полная матрица пар (3.4e9) и n×n-бейзлайны невозможны; поэтому:
  * цели — из дерева напрямую (``tree.depth``/``lca_depth`` через ``tree_targets``, без матрицы);
  * обучение — по сэмплу пар (все рёбра + случайные пары), minibatch;
  * оценка — link-prediction на выборке отложенных рёбер (кандидаты уровня depth-1);
  * baseline — random-проекция (O(k) на пару, без матрицы). Poincaré пропущен (Python-цикл
    по всем рёбрам = узкое место, см. STAGE4_BERKOVICH.md).

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_stage4_berkovich_full.py --epochs 25
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import stage4_eval as ev                                          # noqa: E402
from src.berkovich_encoder import BerkovichEncoder, tree_targets           # noqa: E402
from src.ontology_io import Ontology, load_wordnet, single_parent          # noqa: E402
from src.padic_object import build_padic_tree                              # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "wordnet"))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--sample", type=int, default=200000, help="случайных пар к рёбрам")
    ap.add_argument("--held", type=int, default=300, help="отложенных рёбер для оценки")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    onto = load_wordnet(args.data_dir)
    sp = single_parent(onto.parents)
    node_ids = onto.node_ids
    parents_map = {nid: (() if sp.get(nid) is None else (sp[nid],)) for nid in node_ids}
    roots = [nid for nid in node_ids if sp.get(nid) is None]
    sub = Ontology(name="full", node_ids=node_ids,
                   labels={nid: onto.labels.get(nid, ()) for nid in node_ids},
                   parents=parents_map)
    t = build_padic_tree(sub, synthetic_root=(len(roots) != 1))
    n = t.n_nodes
    edges = t.edges()
    depth, _ = ev.depths(n, edges)
    _, by_depth = ev.nodes_by_depth(n, edges)
    dim = max(2, t.max_depth)
    print(f"FULL WordNet: nodes={n} edges={len(edges)} q={t.q} max_depth={t.max_depth} "
          f"({time.time()-t0:.1f}s)")

    rng = np.random.default_rng(args.seed)
    held = [edges[i] for i in rng.permutation(len(edges))[:args.held]]
    cand_of = lambda c: ev.parent_level_candidates(c, depth, by_depth)     # noqa: E731
    mrr_of = lambda d: ev.mrr(ev.link_prediction(d, held, cand_of))        # noqa: E731

    results: dict = {}

    def run(name, d_fn):
        t1 = time.time()
        results[name] = mrr_of(d_fn)
        print(f"{name:12s} MRR={results[name]:.4f} ({time.time()-t1:.1f}s)")

    # random-проекция (без n×n матрицы)
    re = rng.normal(size=(n, 8))
    run("random", lambda i, j: float(np.linalg.norm(re[int(i)] - re[int(j)])))

    # обучающие пары: все рёбра (dist=1) + случайный сэмпл (цели из дерева; без O(n^2))
    ra = rng.integers(0, n, size=args.sample)
    rb = rng.integers(0, n, size=args.sample)
    msk = ra != rb
    ra, rb = ra[msk], rb[msk]
    ea = np.asarray([e[0] for e in edges], dtype=int)
    eb = np.asarray([e[1] for e in edges], dtype=int)
    A = np.concatenate([ra, ea])
    B = np.concatenate([rb, eb])
    pairs = np.stack([A, B], axis=1)
    T = tree_targets(t, pairs)
    print(f"train pairs={len(pairs)}")

    t1 = time.time()
    enc = BerkovichEncoder(n, dim=dim, q=t.q, seed=args.seed)
    enc.fit(pairs, T, epochs=args.epochs, lr=args.lr, batch=args.batch, seed=args.seed)
    print(f"  (fit {time.time()-t1:.1f}s, loss {enc.loss_history_[0]:.2f}->{enc.loss_history_[-1]:.2f})")
    run("berk_full", enc.dist_fn())

    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "berkovich_full_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"FULL WordNet nodes={n} edges={len(edges)} q={t.q} max_depth={t.max_depth} "
                 f"held={args.held} train_pairs={len(pairs)} epochs={args.epochs} seed={args.seed}\n\n")
        for name, m in results.items():
            fh.write(f"{name:12s} MRR={m:.4f}\n")
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
