# ==============================================================================
# ФАЙЛ: run_stage4_k3.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — первый прогон K3 на WordNet (подграф, held-out рёбра).

Сравнивает p-адический энкодер (A1/L1) с baselines (random, Poincaré, Euclid-one-hot,
co-occurrence+PCA) по K1 (link-prediction: MRR/Hits@k) и K2 (Spearman(d, graph-dist)).

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_stage4_k3.py --limit 1200 --epochs 30
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import stage4_eval as ev          # noqa: E402
from src.baselines import (                # noqa: E402
    PoincareEmbedding,
    cooccurrence_embedding,
    euclidean_distance_matrix,
    onehot_embedding,
)
from src.ontology_io import load_wordnet, single_parent   # noqa: E402
from src.padic_encoder import PadicEncoder               # noqa: E402


def bfs_subgraph(child_of_parent, root, limit):
    order, seen = [root], {root}
    i = 0
    while i < len(order) and len(order) < limit:
        parent = order[i]
        i += 1
        for c in child_of_parent.get(parent, ()):
            if c not in seen:
                seen.add(c)
                order.append(c)
                if len(order) >= limit:
                    break
    return order


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "wordnet"))
    ap.add_argument("--limit", type=int, default=1200)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--dim", type=int, default=10)
    ap.add_argument("--negatives", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default=None,
                    help="id синсета или подстрока метки (иначе — корень онтологии)")
    args = ap.parse_args()

    onto = load_wordnet(args.data_dir)
    sp = single_parent(onto.parents)
    child_of_parent: dict = {}
    for child, parent in sp.items():
        if parent is not None:
            child_of_parent.setdefault(parent, []).append(child)
    roots = [n for n in onto.node_ids if sp.get(n) is None]
    if args.root:
        if args.root in sp:
            root = args.root
        else:
            key = args.root.lower()
            cands = sorted(nid for nid in onto.node_ids
                           if any(key in w for w in onto.labels.get(nid, ())))
            root = cands[0] if cands else (roots[0] if roots else onto.node_ids[0])
    else:
        root = roots[0] if roots else onto.node_ids[0]
    print(f"root: {root} labels={onto.labels.get(root)}")

    nodes = bfs_subgraph(child_of_parent, root, args.limit)
    index = {nid: i for i, nid in enumerate(nodes)}
    n = len(nodes)
    edge_list = [(index[c], index[sp[c]]) for c in nodes if sp.get(c) in index]
    print(f"subgraph: root={root} nodes={n} edges={len(edge_list)}")

    # BFS-глубины в подграфе (рёбра ребёнок->родитель)
    depths, _ = ev.depths(n, edge_list)
    _, by_depth = ev.nodes_by_depth(n, edge_list)
    G = ev.graph_dist_matrix(n, edge_list)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(edge_list))
    n_held = max(1, int(0.2 * len(edge_list)))
    held_idx = perm[:n_held]
    train_idx = perm[n_held:]
    held = [edge_list[i] for i in held_idx]
    train = [edge_list[i] for i in train_idx]
    cand_of = lambda c: ev.parent_level_candidates(c, depths, by_depth)  # noqa: E731

    results = {}

    def evaluate(name, d_fn):
        ranks = ev.link_prediction(d_fn, held, cand_of)
        rho = ev.spearman_dp_graph(d_fn, n, G, m=2000, seed=args.seed)
        results[name] = (ev.mrr(ranks), ev.hits_at_k(ranks, 1),
                         ev.hits_at_k(ranks, 10), rho, len(ranks))
        print(f"{name:16s} MRR={results[name][0]:.4f} "
              f"H@1={results[name][1]:.3f} H@10={results[name][2]:.3f} "
              f"rho={results[name][3]:+.3f} (n={results[name][4]})")

    # random
    rnd = np.random.default_rng(args.seed + 1)
    M = rnd.random((n, n))
    M = (M + M.T) / 2.0
    np.fill_diagonal(M, 0.0)
    evaluate("random", lambda i, j: float(M[int(i), int(j)]))

    # euclidean one-hot / co-occurrence
    evaluate("onehot+euc", ev.euclid_dist_fn(onehot_embedding(n)))
    co = cooccurrence_embedding(n, train, dim=min(args.dim, n - 1), seed=args.seed)
    evaluate("cooc+pca", ev.euclid_dist_fn(co))

    # Poincaré
    t0 = time.time()
    pn = PoincareEmbedding(n, dim=args.dim, seed=args.seed)
    pn.fit(train, negatives=args.negatives, epochs=args.epochs, lr=0.1, seed=args.seed)
    evaluate("poincare", lambda i, j: pn.distance(int(i), int(j)))
    print(f"  (poincare fit {time.time() - t0:.1f}s)")

    # p-adic encoder
    t0 = time.time()
    enc = PadicEncoder(n, dim=args.dim, q=2, seed=args.seed)
    enc.fit(train, negatives=args.negatives, epochs=args.epochs, lr=0.05, seed=args.seed)
    evaluate("padic(A1/L1)", enc.dist_fn())
    print(f"  (padic fit {time.time() - t0:.1f}s)")

    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "k3_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"subgraph root={root} nodes={n} edges={len(edge_list)} held={n_held}\n")
        fh.write(f"config: limit={args.limit} epochs={args.epochs} dim={args.dim} "
                 f"neg={args.negatives} seed={args.seed}\n\n")
        fh.write(f"{'model':16s} {'MRR':>7s} {'H@1':>6s} {'H@10':>6s} {'rho':>7s}\n")
        for name, (mrr, h1, h10, rho, _) in results.items():
            fh.write(f"{name:16s} {mrr:7.4f} {h1:6.3f} {h10:6.3f} {rho:+7.3f}\n")
    print(f"report -> {os.path.join(out_dir, 'k3_report.txt')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
